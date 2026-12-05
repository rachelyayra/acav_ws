
import numpy as np


class EKF:

    def __init__(self):

        # State: [px, py, yaw, gyro_bias, velocity_bias]
        self.n = 5

        self.x = np.zeros(self.n)

        # Initial covariance
        self.P = np.diag([
            0.1,    # px variance (m^2)
            0.1,    # py variance (m^2)
            0.1,    # yaw variance (rad^2)
            0.01,   # gyro bias variance
            0.1     # velocity bias variance
        ])

        # Continuous bias random-walk noise intensities
        self.Q_bias = np.diag([1e-6, 1e-5])

        # Absolute LiDAR observation Jacobian
        # z = [px, py, yaw]
        self.H = np.zeros((3, self.n))

        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0

        self.K = np.zeros((self.n, 3))

    # --------------------------------------------------
    # MOTION MODEL
    # --------------------------------------------------

    def f(self, x, u, dt):

        px, py, psi, bg, bv = x
        v_enc, omega = u

        v = v_enc - bv
        # print(f"v:{v_enc}, omega:{omega} gyro_bias {bg} ")
        omega_corrected = omega - bg

        x_pred = np.array([
            px + v * np.cos(psi) * dt,
            py + v * np.sin(psi) * dt,
            psi + omega_corrected * dt,
            bg,
            bv
        ])

        x_pred[2] = np.arctan2(
            np.sin(x_pred[2]),
            np.cos(x_pred[2])
        )

        return x_pred

    # --------------------------------------------------
    # MOTION MODEL JACOBIAN
    # --------------------------------------------------

    def f_jac(self, x, u, dt):

        _, _, psi, _, bv = x
        v_enc, _ = u

        v = v_enc - bv

        A = np.eye(self.n)

        A[0, 2] = -v * np.sin(psi) * dt
        A[0, 4] = -np.cos(psi) * dt

        A[1, 2] = v * np.cos(psi) * dt
        A[1, 4] = -np.sin(psi) * dt

        A[2, 3] = -dt

        return A

    # --------------------------------------------------
    # ABSOLUTE POSE MEASUREMENT MODEL
    # --------------------------------------------------

    def h(self, x):

        return x[:3].copy()

    # --------------------------------------------------
    # PREDICTION
    # --------------------------------------------------

    def predict(self, u, dt, Q_u):

        """
        u = [forward_velocity, angular_velocity]

        Q_u = covariance of [forward_velocity, angular_velocity]
        """

        x_prev = self.x.copy()
        P_prev = self.P.copy()

        # State prediction
        A = self.f_jac(x_prev, u, dt)

        x_pred = self.f(x_prev, u, dt)

        # print(f'EKF: This is the EKF pred yaw {x_pred[2]}')

        # Input-noise Jacobian
        _, _, psi, _, _ = x_prev

        G = np.zeros((self.n, 2))

        G[0, 0] = np.cos(psi) * dt
        G[1, 0] = np.sin(psi) * dt
        G[2, 1] = dt

        # Bias random-walk noise
        Qd = np.zeros((self.n, self.n))

        Qd[3, 3] = self.Q_bias[0, 0] * dt
        Qd[4, 4] = self.Q_bias[1, 1] * dt

        # Input uncertainty
        Qd += G @ Q_u @ G.T

        # Covariance prediction
        P_pred = A @ P_prev @ A.T + Qd

        # Commit prediction
        self.x = x_pred
        self.P = 0.5 * (P_pred + P_pred.T)

        return self.x.copy(), self.P.copy()

    # --------------------------------------------------
    # ABSOLUTE POSE UPDATE
    # --------------------------------------------------

    def update(self, z_k, R_lidar):

        """
        z_k = [absolute_px, absolute_py, absolute_yaw]

        R_lidar = covariance of absolute LiDAR pose
        """

        # Predicted measurement
        z_pred = self.h(self.x)

        # Innovation
        innovation = z_k - z_pred

        # Wrap yaw innovation
        innovation[2] = np.arctan2(
            np.sin(innovation[2]),
            np.cos(innovation[2])
        )

        # Innovation covariance
        S = self.H @ self.P @ self.H.T + R_lidar

        S = 0.5 * (S + S.T)

        # Kalman gain
        K = np.linalg.solve(
            S,
            self.H @ self.P
        ).T

        # State correction
        self.x = self.x + K @ innovation

        # Wrap yaw
        self.x[2] = np.arctan2(
            np.sin(self.x[2]),
            np.cos(self.x[2])
        )

        # Joseph covariance update
        I = np.eye(self.n)

        M = I - K @ self.H

        P_new = (
            M @ self.P @ M.T
            + K @ R_lidar @ K.T
        )

        self.P = 0.5 * (P_new + P_new.T)

        self.K = K



        return self.x.copy(), self.P.copy()

    # --------------------------------------------------
    # PREDICTION + UPDATE
    # --------------------------------------------------

    def run(self, u, z_k, dt, R_lidar, Q_u):

        self.predict(u, dt, Q_u)

        

        self.update(z_k, R_lidar)

        return self.x.copy(), self.P.copy()
