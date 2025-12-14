from quality import TrackQuality


def test_track_quality_hits_and_misses_adjust_detectability():
    q = TrackQuality(forgetting=1.0, miss_penalty=0.2)

    q.register_hit(1, gamma=1.0, frame_idx=0)
    detect_after_hit = q.detectability(1)

    q.expected_visible_missing(1, penalty=0.2)
    detect_after_miss = q.detectability(1)

    assert detect_after_hit > 0.5
    assert detect_after_miss < detect_after_hit


if __name__ == "__main__":
    import pytest

    pytest.main([__file__])
