# EKF with* gyro bias in the state

# state x = [ X, Y, psi, b] where position X,Y [m] and heading psi [rad] in the odom frame and gyro bias b [rad/s]
# inputs u = [v, omega] where v is encoder speed [m/s] and omega is gyro yaw rate [rad/s]

# Model f(x, u) (RK2 as in dead reckoning, with now the bias removed from the gyro):
# psi_mid = psi + (omega - b) * T / 2
# X(k+1) = X + v * T * cos(psi_mid)
# Y(k+1) = Y + v * T * sin(psi_mid)
# psi(k+1) = psi + (omega - b) * T
# b(k+1) = b where the bias is unknown constant , using estimation of unknown parameters with EKF , b(k+1)=b(k) const.

# Measurement g(x), only while the car stands still
# standing still -> v = 0 -> true yaw rate r = v / L * tan(delta) * cos(beta) = 0 where R*tan(delta)=L so tan(delta)/L = 1/R and v*1/R = v/R = omega the yaw
# so the gyro reads only its bias: y = omega = b + noise -> C = [0, 0, 0, 1]

# Kalman filter , prediction and then correction with measurement ( in Ekf A and C are the Jacobians of g and g):
# prediction: x_pred = f(x_hat ,u)
#             p_pred = A * P * A' + Q
# correction: L = p_pred * C' * (C * p_pred * C' + R)^-1
#             x_hat = x_pred + L * (y - C * x_pred)
#             p = p_pred - L * C * p_pred

# Q comes from the sensor noise that enters through inputs: Q =  B * W * B' , B = df/du
# W = diag(var_v, var_omega), the variances the sensors put in their own messages directly.

# Input: /sensors/wheel_odom, /sensors/imu
# Output: /estimation/ekf (nav_msgs/Odometry with pose covariance)
# Run: python3 ekf_bias.py (after "ded")

import math
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu

def main():
    rclpy.init()
    node = rclpy.create_node("ekf_bias")

    # Standing still = no encoder tick for this many steps in a row (20 steps = 1s at 20Hz)
    node.declare_parameter("still_steps", 20)
    # PLACEHOLDER: prior std of the bias, only has to be larger than any bias we expect (R2: IMU datasheet)
    node.declare_parameter("bias_std0", 0.01)
    # Bias random walk [rad/s per sqrt(s)] , 0 = the bias never changes which is true in our simulation
    node.declare_parameter("bias_rw", 0.0)
    # Calibration from measurements , not tuned:
    # Gyro reads (1 + k) * true_rate , by true rate i mean the actual result.
    node.declare_parameter("gyro_scale", 1.0) # 1 + k (sim: 1.00889 from check_heading B/A)
    # Encoder reads (1 + s) * true_rate
    node.declare_parameter("enc_scale", 1.0) # 1 + s (sim: 1.02, the scale_error of wheel_odom_node)


    still_steps = node.get_parameter("still_steps").value
    bias_std0 = node.get_parameter("bias_std0").value
    bias_rw = node.get_parameter("bias_rw").value
    gyro_scale = node.get_parameter("gyro_scale").value
    enc_scale = node.get_parameter("enc_scale").value

    pub = node.create_publisher(Odometry, "/estimation/ekf", 10)

    # Initial estimate and covariance
    # the pose is exactly  (0,0,0) at the start, because the odom frame is defined there previously -> variance 0
    # the bias is unknown -> estimate 0 with large covariance
    x_hat = np.zeros(4)
    P = np.diag([0.0, 0.0, 0.0, bias_std0 ** 2])

    state = {
        "x_hat": x_hat, #latest estimate of X, Y, psi, b
        "P": P, # state error covariance matrix
        "omega": 0.0, # latest gyro yaw rate
        "var_omega": 0.0, # latest gyro yaw rate's variance from the IMU Message
        "last_t": None, # last tick arrived
        "zero_ticks": 0, # how many steps in row without encoder tick
        "n_updates": 0, # how many bias measurements were used
        "steps": 0,
    }

    # The gyro: keep the latest yaw rate and its noise covariance
    def on_imu(msg):
        state["omega"] = msg.angular_velocity.z
        state["var_omega"] = msg.angular_velocity_covariance[8]

    # The encoder: every new speed measurement runs one filter step
    def on_wheel(msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if state["last_t"] is None: # first time
            state["last_t"] = t
            return

        T = t- state["last_t"]  # next times setting t
        state["last_t"] = t
        if T <= 0.0:
            return # no time passed or an error in time so no change

        v = msg.twist.twist.linear.x / enc_scale
        var_v = msg.twist.covariance[0] / ( enc_scale * enc_scale)
        omega = state["omega"]
        var_omega = state["var_omega"]
        x_hat = state["x_hat"]
        P = state["P"]
        X, Y, psi,b = x_hat

        # checking the standing still times
        if v == 0:
            state["zero_ticks"] = state["zero_ticks"] + 1
        else:
            state["zero_ticks"] = 0
        standing = state["zero_ticks"] >= still_steps

        # How much gyro turns the heading in this step.
        # Standing still the true yaw rate r = 0, so the heading must not change: the gyro is not used in motion prediction in standing still moments and so assumption of motion and sensor measurement independence is satisfied Z = 0
        if standing:
            gyro_gain = 0.0
            var_v = 0.0
        else:
            gyro_gain = T / gyro_scale

        # 1 - PREDICTION

        rate = omega - b  # gyro yaw rate with bias removed 
        psi_mid = psi + rate * gyro_gain / 2.0 # heading in the middle of the step (RK2)
        c = math.cos(psi_mid)
        s = math.sin(psi_mid)

        x_pred = np.array([
            X + v * T * c,
            Y + v * T * s,
            psi + rate * gyro_gain,
            b
        ])

        # A = df/dx, one row per new state, one column per old state [X, Y, psi, b]
        # (d psi_mid / d b = -gyro_gain / 2)
        A = np.array([
            [1.0, 0.0, -v * T * s, v * T * s * gyro_gain / 2.0],
            [0.0, 1.0,  v * T * c, -v * T * c * gyro_gain / 2.0],
            [0.0, 0.0,  1.0,       -gyro_gain],
            [0.0, 0.0,  0.0,        1.0],
        ])
 
        # B = df/du, one column per input [v, omega]
        # (d psi_mid / d omega = gyro_gain / 2)
        B = np.array([
            [T * c, -v * T * s * gyro_gain / 2.0],
            [T * s,  v * T * c * gyro_gain / 2.0],
            [0.0,    gyro_gain],
            [0.0,    0.0],
        ])

        # Q: input noise mapped into the state, plus the bias random walk
        W = np.diag([var_v, var_omega])
        Q = B @ W @ B.T
        Q[3,3] = Q[3,3] + bias_rw ** 2 * T

        P_pred = A @ P @ A.T + Q

        # 2 - CORRECTION

        if standing:
            C = np.array([0.0, 0.0, 0.0, 1.0]) # y = b
            R = var_omega
            y = omega 

            S = C @ P_pred @ C + R # inside of the paranthesis
            L = P_pred @ C / S # gain, one entry per state
            x_hat = x_pred + L * (y - C @ x_pred)
            P = P_pred - np.outer(L, C @ P_pred)
            state["n_updates"] = state["n_updates"] + 1
        else:
            x_hat = x_pred
            P = P_pred

        state["x_hat"] = x_hat
        state["P"] = P

        # 3 - PUBLISH pose, velocity and the pose covariance
        out = Odometry()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = "odom"
        out.child_frame_id = "base_link_ekf"
        out.pose.pose.position.x = x_hat[0]
        out.pose.pose.position.y = x_hat[1]
        out.pose.pose.orientation.z = math.sin(x_hat[2] / 2.0)
        out.pose.pose.orientation.w = math.cos(x_hat[2] / 2.0)
        out.twist.twist.linear.x = v
        out.twist.twist.angular.z = (omega - x_hat[3]) * gyro_gain / T

        # pose.covariance is 6x6 over [x, y, z, roll, pitch, yaw] stored row by row (index = row * 6 + col)
        # our X, Y, psi are rows/columns 0(X) 1(Y) and 5(yaw=psi)
        rows = [0, 1, 5]
        for i in range(3):
            for j in range(3):
                out.pose.covariance[rows[i] * 6 + rows[j]] = P[i,j]
        pub.publish(out)

        # Every 5 s of simulation: print the bias estimate
        state["steps"] = state["steps"] + 1
        if state["steps"] % 100 == 0: # we work in 20hz so 100hz is in 5s
            print("t =", round(t, 1),
                  " bias =", round(x_hat[3], 5), "rad/s",
                  " sigma_b =", round(math.sqrt(P[3, 3]), 5),
                  " sigma_psi =", round(math.sqrt(P[2, 2]), 4), "rad",
                  " bias updates =", state["n_updates"])

    node.create_subscription(Imu, "/sensors/imu", on_imu, 10)
    node.create_subscription(Odometry, "/sensors/wheel_odom", on_wheel, 10)
    print("ekf_bias running: still_steps =", still_steps, ", bias_std0 =", bias_std0, ", bias_rw =", bias_rw, ", gyro_scale =", gyro_scale, ", enc_scale =", enc_scale)
    

    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        print("final bias estimate:", round(state["x_hat"][3], 5), "rad/s,",
            "sigma_b:", round(math.sqrt(state["P"][3, 3]), 5), ",",
            "bias updates:", state["n_updates"])
        node.destroy_node()
        rclpy.try_shutdown()

    
if _name_ == "_main_":
    main()