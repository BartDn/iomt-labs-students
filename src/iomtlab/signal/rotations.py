"""Reference frames, tilt and sensor fusion (block 1.1).

* a window is (N, 6): accelerometer [m/s²], gyroscope [rad/s];
* Android device frame: x right, y up the screen, z out of the screen;
* at rest, screen up, the accelerometer reads (0, 0, +g) (specific force);
* angles in radians; roll x, pitch y, yaw z; R = Rz Ry Rx.
The gyroscope is a pseudovector: rotate accepts proper rotations only (det R = +1).
"""

from __future__ import annotations

import numpy as np

from iomtlab.config import TARGET_HZ

__all__ = ["GRAVITY", "rotation_matrix", "rotate", "tilt_angles", "complementary_filter"]

#: m/s².
GRAVITY = 9.81


# ─────────────────────────────────────────────────── rotation matrices
def rotation_matrix(roll: float = 0.0, pitch: float = 0.0,
                    yaw: float = 0.0) -> np.ndarray:
    """ZYX rotation matrix from Euler angles in radians: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    # roll first, then pitch, then yaw
    return rz @ ry @ rx


# ─────────────────────────────────────────────────── orientation tools
def rotate(X: np.ndarray, R: np.ndarray) -> np.ndarray:
    """X (N, 6) rotated by R (3, 3), the same R for both sensors; R must be orthogonal with det +1."""
    X = np.asarray(X)
    R = np.asarray(R, dtype=np.float64)
    if R.shape != (3, 3):
        raise ValueError(f"R deve essere (3, 3), non {R.shape}")
    if not np.allclose(R @ R.T, np.eye(3), atol=1e-6):
        raise ValueError("R non è ortogonale")
    if np.linalg.det(R) < 0:
        raise ValueError("R è una riflessione (det < 0): il giroscopio non si "
                         "trasforma come un vettore sotto riflessione")
    out = np.empty_like(X, dtype=np.float64)
    # rows are samples: X @ R.T
    out[:, 0:3] = X[:, 0:3] @ R.T
    out[:, 3:6] = X[:, 3:6] @ R.T
    return out.astype(X.dtype, copy=False)


def tilt_angles(acc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(roll, pitch) in radians from the direction of gravity (low-pass first); yaw is not observable.
    acc: (N, 3) or (N, 6)."""
    a = np.asarray(acc, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] not in (3, 6):
        raise ValueError(f"acc deve essere (N, 3) o (N, 6), non {a.shape}")
    ax, ay, az = a[:, 0], a[:, 1], a[:, 2]
    roll = np.arctan2(ay, az)
    pitch = np.arctan2(-ax, np.hypot(ay, az))
    return roll, pitch


def complementary_filter(X: np.ndarray, fs: float = TARGET_HZ,
                         tau: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Complementary filter: ang[k] = alpha (ang[k-1] + omega[k] dt) + (1 - alpha) ang_acc[k], alpha = tau / (tau + dt).

    Gyroscope above the crossover tau [s], accelerometer below; starts from the accelerometer tilt.
    X (N, 6) at fs Hz; returns (roll, pitch) in radians.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != 6:
        raise ValueError(f"X deve essere (N, 6), non {X.shape}")
    dt = 1.0 / float(fs)
    alpha = tau / (tau + dt)
    roll_a, pitch_a = tilt_angles(X)
    gx, gy = X[:, 3], X[:, 4]

    roll = np.empty(len(X))
    pitch = np.empty(len(X))
    roll[0], pitch[0] = roll_a[0], pitch_a[0]
    for k in range(1, len(X)):
        roll[k] = alpha * (roll[k - 1] + gx[k] * dt) + (1 - alpha) * roll_a[k]
        pitch[k] = alpha * (pitch[k - 1] + gy[k] * dt) + (1 - alpha) * pitch_a[k]
    return roll, pitch
