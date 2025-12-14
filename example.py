import numpy as np
from pose_ekf import PoseEKF


def simulate_frame(ekf: PoseEKF, frame_idx: int, landmarks: dict[int, np.ndarray]):
    """Simulate noisy observations with some outliers and missing detections."""
    observations: dict[int, np.ndarray] = {}
    true_pose = ekf.x.copy()
    p = true_pose[0:3]
    R_cw = np.eye(3)

    for lm_id, Xw in landmarks.items():
        Xc = R_cw @ (Xw - p)
        if Xc[2] <= 0:
            continue
        uv = ekf.K @ (Xc / Xc[2])
        uv = uv[0:2] + np.random.randn(2) * ekf.pixel_sigma

        # randomly drop some observations (flicker)
        if np.random.rand() < 0.2:
            continue

        # inject a few outliers
        if np.random.rand() < 0.1:
            uv = np.array([
                np.random.uniform(0, ekf.W),
                np.random.uniform(0, ekf.H),
            ])
        observations[lm_id] = uv
    return observations


def main():
    np.random.seed(0)
    K = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], dtype=float)
    ekf = PoseEKF(K, image_size=(640, 480))

    # Create fixed landmarks around the origin
    landmarks = {i: np.random.randn(3) * 3 + np.array([0, 0, 8]) for i in range(40)}

    for frame_idx in range(5):
        ekf.predict(dt=1.0 / 30.0)
        observations = simulate_frame(ekf, frame_idx, landmarks)

        ids, Xw, z_px, gammas = ekf.process_frame(
            frame_idx,
            landmarks,
            observations,
        )
        ekf.update_points_weighted(ids, Xw, z_px, gammas)

        print(f"Frame {frame_idx}: used {len(ids)} points; position {ekf.x[0:3]}")

    # Show per-point detectability summary
    detect_summary = {i: ekf.quality.tracks[i].detectability for i in sorted(ekf.quality.tracks)}
    top_items = sorted(detect_summary.items(), key=lambda kv: kv[1], reverse=True)[:5]
    print("Top detectability landmarks:", top_items)


if __name__ == "__main__":
    main()
