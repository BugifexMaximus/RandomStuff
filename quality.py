from dataclasses import dataclass
from typing import Dict


@dataclass
class TrackStats:
    alpha: float = 1.0
    beta: float = 1.0
    last_seen_frame: int = -10**9
    miss_streak: int = 0
    age: int = 0

    @property
    def detectability(self) -> float:
        return float(self.alpha / (self.alpha + self.beta))


class TrackQuality:
    """Maintain per-landmark detectability independent of the EKF."""

    def __init__(self, *, forgetting: float = 0.98, miss_penalty: float = 0.2):
        self.forgetting = float(forgetting)
        self.default_miss_penalty = float(miss_penalty)
        self.tracks: Dict[int, TrackStats] = {}

    def get(self, lm_id: int) -> TrackStats:
        if lm_id not in self.tracks:
            self.tracks[lm_id] = TrackStats()
        return self.tracks[lm_id]

    def detectability(self, lm_id: int) -> float:
        return self.get(lm_id).detectability

    def apply_forgetting(self, stats: TrackStats) -> None:
        stats.alpha *= self.forgetting
        stats.beta *= self.forgetting

    def register_hit(self, lm_id: int, gamma: float, frame_idx: int) -> None:
        stats = self.get(lm_id)
        self.apply_forgetting(stats)
        stats.alpha += float(gamma)
        stats.beta += float(1.0 - gamma)
        stats.last_seen_frame = frame_idx
        stats.miss_streak = 0
        stats.age += 1

    def register_miss(self, lm_id: int, *, penalty: float | None = None) -> None:
        stats = self.get(lm_id)
        self.apply_forgetting(stats)
        stats.beta += float(self.default_miss_penalty if penalty is None else penalty)
        stats.miss_streak += 1

    def expected_visible_missing(self, lm_id: int, *, penalty: float | None = None) -> None:
        """Convenience wrapper for penalizing expected-visible but unobserved landmarks."""
        self.register_miss(lm_id, penalty=penalty)


__all__ = ["TrackQuality", "TrackStats"]
