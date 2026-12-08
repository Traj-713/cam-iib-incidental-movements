import numpy as np

class Kalman2DConstantVelocity:
    """
    Constant-velocity Kalman filter for 2D cursor smoothing.

    State: [x, y, vx, vy]^T
    Measurement: [x, y]^T  (your decoder's predicted position)

    Typical use:
        kf = Kalman2DConstantVelocity(dt=1/120, process_var=2000, meas_var=400)
        kf.reset(x0, y0)
        x_s, y_s = kf.step(zx, zy)

    Tuning:
      - meas_var: how noisy the decoder position is (bigger => more smoothing / more reliance on model)
      - process_var: how much you expect velocity to change (bigger => more responsive / less smoothing)
    """
    def __init__(self, dt: float, process_var: float = 5000.0, meas_var: float = 400.0):
        self.dt = float(dt)

        # State transition
        dt = self.dt
        self.F = np.array([
            [1, 0, dt, 0 ],
            [0, 1, 0,  dt],
            [0, 0, 1,  0 ],
            [0, 0, 0,  1 ],
        ], dtype=float)

        # Measurement model
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=float)

        # Process noise (white accel model)
        # Q = q * [[dt^4/4, ..., dt^3/2],
        #          [..., dt^2]]
        q = float(process_var)
        dt2, dt3, dt4 = dt*dt, dt*dt*dt, dt*dt*dt*dt
        self.Q = q * np.array([
            [dt4/4, 0,     dt3/2, 0    ],
            [0,     dt4/4, 0,     dt3/2],
            [dt3/2, 0,     dt2,   0    ],
            [0,     dt3/2, 0,     dt2  ],
        ], dtype=float)

        # Measurement noise
        r = float(meas_var)
        self.R = np.array([
            [r, 0],
            [0, r],
        ], dtype=float)

        # State estimate and covariance
        self.x = np.zeros((4, 1), dtype=float)
        self.P = np.eye(4, dtype=float) * 1e3
        self.initialized = False

    def reset(self, x0: float, y0: float, vx0: float = 0.0, vy0: float = 0.0, P0: float = 1e3):
        self.x[:] = np.array([[x0], [y0], [vx0], [vy0]], dtype=float)
        self.P[:] = np.eye(4, dtype=float) * float(P0)
        self.initialized = True

    def step(self, zx: float, zy: float):
        if not self.initialized:
            self.reset(zx, zy)

        # --- Predict ---
        x_pred = self.F @ self.x
        P_pred = self.F @ self.P @ self.F.T + self.Q

        # --- Update ---
        z = np.array([[zx], [zy]], dtype=float)
        y = z - (self.H @ x_pred)                         # innovation
        S = self.H @ P_pred @ self.H.T + self.R           # innovation cov
        K = P_pred @ self.H.T @ np.linalg.inv(S)          # Kalman gain

        self.x = x_pred + (K @ y)
        I = np.eye(4)
        self.P = (I - K @ self.H) @ P_pred

        return float(self.x[0, 0]), float(self.x[1, 0]), float(self.x[2, 0]), float(self.x[3, 0])


# -------------------- Minimal integration example --------------------
# In your game setup (once):
# kf = Kalman2DConstantVelocity(dt=1/120, process_var=5000, meas_var=900)
#
# In your decoder loop each frame (after pixel_prediction):
# zx, zy = float(pixel_prediction[0,0]), float(pixel_prediction[0,1])
# x_s, y_s, vx_s, vy_s = kf.step(zx, zy)
# control_ball.update(dt, decoded_position=(int(x_s), int(y_s)))
