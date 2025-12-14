import numpy as np

from quality import TrackQuality, TrackStats


# ----------------------------
# SO(3) helpers
# ----------------------------

def hat(w: np.ndarray) -> np.ndarray:
    wx, wy, wz = w
    return np.array([[0.0, -wz, wy], [wz, 0.0, -wx], [-wy, wx, 0.0]], dtype=float)


def so3_exp(phi: np.ndarray) -> np.ndarray:
    theta = np.linalg.norm(phi)
    if theta < 1e-12:
        return np.eye(3) + hat(phi)
    axis = phi / theta
    K = hat(axis)
    s = np.sin(theta)
    c = np.cos(theta)
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def so3_log(R: np.ndarray) -> np.ndarray:
    tr = np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0)
    theta = np.arccos(tr)
    if theta < 1e-12:
        return np.zeros(3)
    w_hat = (R - R.T) * (0.5 / np.sin(theta))
    return theta * np.array([w_hat[2, 1], w_hat[0, 2], w_hat[1, 0]])


def so3_compose(r1: np.ndarray, r2: np.ndarray) -> np.ndarray:
    return so3_log(so3_exp(r1) @ so3_exp(r2))


def project_point(K: np.ndarray, Xc: np.ndarray) -> np.ndarray:
    x, y, z = Xc
    if z <= 1e-9:
        return np.array([np.nan, np.nan])
    u = K[0, 0] * (x / z) + K[0, 2]
    v = K[1, 1] * (y / z) + K[1, 2]
    return np.array([u, v], dtype=float)


class PoseEKF:
    """Minimal 6DoF pose EKF with per-point quality metrics."""

    def __init__(
        self,
        K: np.ndarray,
        image_size: tuple[int, int],
        *,
        x0: np.ndarray | None = None,
        P0: np.ndarray | None = None,
        sigma_a: float = 2.0,
        sigma_alpha: float = 2.0,
        pixel_sigma: float = 2.0,
        outlier_area: float | None = None,
        forgetting: float = 0.98,
        quality: TrackQuality | None = None,
    ):
        self.K = K.astype(float)
        self.W, self.H = int(image_size[0]), int(image_size[1])

        self.x = np.zeros(12) if x0 is None else x0.astype(float).copy()
        self.P = np.eye(12) * 1e-2 if P0 is None else P0.astype(float).copy()

        self.sigma_a = float(sigma_a)
        self.sigma_alpha = float(sigma_alpha)
        self.pixel_sigma = float(pixel_sigma)

        if outlier_area is None:
            outlier_area = self.W * self.H
        self.outlier_area = float(outlier_area)
        self.forgetting = float(forgetting)

        self.quality = quality or TrackQuality(forgetting=forgetting)

    # ---------------- motion model ----------------
    def f(self, x: np.ndarray, dt: float) -> np.ndarray:
        p = x[0:3]
        r = x[3:6]
        v = x[6:9]
        w = x[9:12]

        p_new = p + v * dt
        r_new = so3_compose(r, w * dt)

        x_new = x.copy()
        x_new[0:3] = p_new
        x_new[3:6] = r_new
        x_new[6:9] = v
        x_new[9:12] = w
        return x_new

    def predict(self, dt: float) -> None:
        x_pred = self.f(self.x, dt)

        eps = 1e-6
        F = np.eye(12)
        for j in range(12):
            dx = np.zeros(12)
            dx[j] = eps
            xp = self.f(self.x + dx, dt)
            xm = self.f(self.x - dx, dt)
            F[:, j] = (xp - xm) / (2.0 * eps)

        Q = np.zeros((12, 12))
        sa2 = self.sigma_a**2
        sal2 = self.sigma_alpha**2
        I3 = np.eye(3)
        Q_p = (dt**4 / 4.0) * sa2 * I3
        Q_pv = (dt**3 / 2.0) * sa2 * I3
        Q_v = (dt**2) * sa2 * I3
        Q_r = (dt**4 / 4.0) * sal2 * I3
        Q_rw = (dt**3 / 2.0) * sal2 * I3
        Q_w = (dt**2) * sal2 * I3

        Q[0:3, 0:3] = Q_p
        Q[0:3, 6:9] = Q_pv
        Q[6:9, 0:3] = Q_pv
        Q[6:9, 6:9] = Q_v

        Q[3:6, 3:6] = Q_r
        Q[3:6, 9:12] = Q_rw
        Q[9:12, 3:6] = Q_rw
        Q[9:12, 9:12] = Q_w

        P_pred = F @ self.P @ F.T + Q
        self.x = x_pred
        self.P = P_pred

    # ---------------- measurement ----------------
    def h_i(self, x: np.ndarray, Xw: np.ndarray) -> tuple[np.ndarray, float]:
        p = x[0:3]
        r = x[3:6]
        R_cw = so3_exp(r)
        Xc = R_cw @ (Xw - p)
        z = float(Xc[2])
        zhat = project_point(self.K, Xc)
        return zhat, z

    def H_i_numeric(self, x: np.ndarray, Xw: np.ndarray) -> np.ndarray:
        eps = 1e-6
        z0, _ = self.h_i(x, Xw)
        if np.any(~np.isfinite(z0)):
            return np.full((2, 12), np.nan)

        H = np.zeros((2, 12))
        for j in range(12):
            dx = np.zeros(12)
            dx[j] = eps
            zp, _ = self.h_i(x + dx, Xw)
            zm, _ = self.h_i(x - dx, Xw)
            if np.any(~np.isfinite(zp)) or np.any(~np.isfinite(zm)):
                H[:, j] = np.nan
            else:
                H[:, j] = (zp - zm) / (2.0 * eps)
        return H

    def _mixture_responsibility(self, nu: np.ndarray, S: np.ndarray, pi: float) -> float:
        try:
            Sinv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return 0.0
        detS = float(np.linalg.det(S))
        if detS <= 1e-18:
            return 0.0
        norm_const = 1.0 / (2.0 * np.pi * np.sqrt(detS))
        ll_g = norm_const * np.exp(-0.5 * float(nu.T @ Sinv @ nu))
        ll_u = 1.0 / self.outlier_area
        num = pi * ll_g
        den = num + (1.0 - pi) * ll_u
        if den <= 0.0:
            return 0.0
        return float(np.clip(num / den, 0.0, 1.0))

    # ---------------- per-point evaluation ----------------
    def _single_update_delta(self, H: np.ndarray, nu: np.ndarray, R_eff: np.ndarray) -> np.ndarray:
        S = H @ self.P @ H.T + R_eff
        Sinv = np.linalg.inv(S)
        K = self.P @ H.T @ Sinv
        dx = K @ nu
        return dx[0:6]

    def _whiten(self, v: np.ndarray, eps: float = 1e-9) -> np.ndarray:
        Ppose = self.P[0:6, 0:6]
        A = np.linalg.inv(Ppose + eps * np.eye(6))
        W = np.linalg.cholesky(A)
        return W @ v

    def estimation_value_trace(self, H: np.ndarray, R_eff: np.ndarray) -> float:
        Hpose = H[:, 0:6]
        Ppose = self.P[0:6, 0:6]
        S = H @ self.P @ H.T + R_eff
        Sinv = np.linalg.inv(S)
        A = Hpose.T @ Sinv @ Hpose
        dP = Ppose @ A @ Ppose
        W = np.diag([1, 1, 1, 1, 1, 1])
        return float(np.trace(W @ dP))

    # ---------------- selection + update ----------------
    def process_frame(
        self,
        frame_idx: int,
        landmarks: dict[int, np.ndarray],
        observations: dict[int, np.ndarray],
        *,
        gate_chi2: float = 9.21,
        gamma_min: float = 0.2,
        detect_min: float = 0.6,
        miss_penalty: float = 0.2,
        cluster_sigma: float = 2.0,
        cluster_tau: float = 3.0,
        max_points: int = 60,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        baseR = (self.pixel_sigma**2) * np.eye(2)
        observed_ids = set(int(i) for i in observations.keys())

        # first pass: apply miss penalty for expected-visible points that are absent
        for lm_id, Xw in landmarks.items():
            zhat, depth = self.h_i(self.x, Xw)
            visible = depth > 0.1 and np.all(np.isfinite(zhat)) and self._in_image(zhat)
            if visible and int(lm_id) not in observed_ids:
                self.quality.expected_visible_missing(int(lm_id), penalty=miss_penalty)

        entries = []
        deltas = []

        for lm_id in observed_ids:
            Xw = landmarks[lm_id]
            zi = observations[lm_id].astype(float)

            zhat, depth = self.h_i(self.x, Xw)
            if depth <= 0.1 or not np.all(np.isfinite(zhat)):
                continue

            H = self.H_i_numeric(self.x, Xw)
            if np.any(~np.isfinite(H)):
                continue

            nu = zi - zhat
            S = H @ self.P @ H.T + baseR
            try:
                Sinv = np.linalg.inv(S)
            except np.linalg.LinAlgError:
                continue
            chi2 = float(nu.T @ Sinv @ nu)
            if chi2 > gate_chi2:
                self.quality.register_hit(int(lm_id), 0.0, frame_idx)
                continue

            pi = self.quality.detectability(int(lm_id))
            gamma = self._mixture_responsibility(nu, S, pi)
            self.quality.register_hit(int(lm_id), gamma, frame_idx)

            R_eff = baseR / max(gamma, 1e-3)
            delta_pose = self._single_update_delta(H, nu, R_eff)
            delta_white = self._whiten(delta_pose)
            deltas.append(delta_white)

            detect = self.quality.detectability(int(lm_id))
            entries.append((lm_id, Xw, zi, gamma, H, R_eff, detect, delta_white))

        if not entries:
            return np.array([], dtype=int), np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0,))

        # consensus in whitened pose-correction space
        deltas_arr = np.stack([e[7] for e in entries], axis=0)
        med = np.median(deltas_arr, axis=0)
        dists = np.linalg.norm(deltas_arr - med, axis=1)

        selected = []
        for dist, data in zip(dists, entries):
            lm_id, Xw, zi, gamma, H, R_eff, detect, _ = data
            cluster_w = np.exp(-0.5 * (dist**2) / (cluster_sigma**2)) if dist < cluster_tau else 0.0
            gamma_c = gamma * cluster_w
            if gamma_c < gamma_min or detect < detect_min:
                continue
            info = self.estimation_value_trace(H, R_eff)
            selected.append((info, lm_id, Xw, zi, max(gamma_c, 1e-3)))

        if not selected:
            return np.array([], dtype=int), np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0,))

        selected.sort(key=lambda t: t[0], reverse=True)
        selected = selected[:max_points]

        ids = np.array([s[1] for s in selected], dtype=int)
        Xw_sel = np.stack([s[2] for s in selected], axis=0)
        z_sel = np.stack([s[3] for s in selected], axis=0)
        gammas = np.array([s[4] for s in selected], dtype=float)
        return ids, Xw_sel, z_sel, gammas

    def update_points_weighted(
        self,
        landmark_ids: np.ndarray,
        Xw: np.ndarray,
        z_px: np.ndarray,
        gammas: np.ndarray,
        *,
        max_iters: int = 2,
    ) -> None:
        if len(landmark_ids) == 0:
            return
        baseR = (self.pixel_sigma**2) * np.eye(2)

        for _ in range(max_iters):
            H_list, nu_list, R_list = [], [], []
            for i in range(len(landmark_ids)):
                Xi = Xw[i]
                zi = z_px[i]
                gamma = float(gammas[i])
                zhat, _ = self.h_i(self.x, Xi)
                if np.any(~np.isfinite(zhat)):
                    continue
                nu = zi - zhat
                H = self.H_i_numeric(self.x, Xi)
                if np.any(~np.isfinite(H)):
                    continue
                R_eff = baseR / max(gamma, 1e-6)
                H_list.append(H)
                nu_list.append(nu)
                R_list.append(R_eff)

            if not H_list:
                return

            Hs = np.vstack(H_list)
            nus = np.hstack(nu_list)
            Rblk = np.zeros((2 * len(R_list), 2 * len(R_list)))
            for k, Rk in enumerate(R_list):
                Rblk[2 * k : 2 * k + 2, 2 * k : 2 * k + 2] = Rk

            S = Hs @ self.P @ Hs.T + Rblk
            try:
                Sinv = np.linalg.inv(S)
            except np.linalg.LinAlgError:
                return
            K = self.P @ Hs.T @ Sinv
            dx = K @ nus
            self.x = self.x + dx
            self.P = (np.eye(12) - K @ Hs) @ self.P

    # ---------------- misc ----------------
    def _in_image(self, uv: np.ndarray) -> bool:
        u, v = float(uv[0]), float(uv[1])
        return 0 <= u < self.W and 0 <= v < self.H


__all__ = [
    "PoseEKF",
    "TrackQuality",
    "TrackStats",
    "hat",
    "so3_exp",
    "so3_log",
    "so3_compose",
    "project_point",
]
