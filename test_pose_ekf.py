import numpy as np

from pose_ekf import PoseEKF, TrackStats


def test_process_frame_respects_detectability_threshold():
    K = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], dtype=float)
    ekf = PoseEKF(K, image_size=(640, 480))

    # Two landmarks directly in front of the camera
    landmarks = {
        1: np.array([0.0, 0.0, 5.0]),
        2: np.array([0.5, 0.0, 5.0]),
    }

    # Observations align with predictions (zero residuals)
    observations = {}
    for lm_id, Xw in landmarks.items():
        uv, _ = ekf.h_i(ekf.x, Xw)
        observations[lm_id] = uv

    # High detectability for lm 1, low for lm 2
    ekf.quality.tracks[1] = TrackStats(alpha=1.0, beta=0.1)
    ekf.quality.tracks[2] = TrackStats(alpha=0.1, beta=1.0)

    ids, Xw_sel, z_px, gammas = ekf.process_frame(
        frame_idx=0,
        landmarks=landmarks,
        observations=observations,
        detect_min=0.6,
        gamma_min=0.0,
    )

    assert list(ids) == [1]
    assert Xw_sel.shape[0] == 1
    assert z_px.shape[0] == 1
    assert gammas.shape[0] == 1


if __name__ == "__main__":
    import pytest

    pytest.main([__file__])
