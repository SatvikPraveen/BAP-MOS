"""Fixed-ratio box / point / both prompts."""

import hashlib
import numpy as np
from typing import Dict


class ThreeWaySampler:
    """Pick box, point or both for each training sample, in proportion to the three weights."""
    
    def __init__(self, box_weight: float, point_weight: float, both_weight: float, seed: int = 0):
        assert box_weight > 0, "box_weight must be positive"
        assert point_weight > 0, "point_weight must be positive"
        assert both_weight > 0, "both_weight must be positive"
        
        total = box_weight + point_weight + both_weight
        self.box_prob = box_weight / total
        self.point_prob = point_weight / total
        self.both_prob = both_weight / total
        
        self.box_weight = box_weight
        self.point_weight = point_weight
        self.both_weight = both_weight
        self.seed = seed
        
        self.rng = np.random.default_rng(seed)
        
        self.counts = {"box": 0, "point": 0, "both": 0}
        self.total_samples = 0
    
    def sample_prompt_mode(self, sample_id: str, epoch: int = 0) -> str:
        """"box", "point" or "both" for one sample.
        The draw depends only on (sample_id, epoch, seed), not on call order."""
        # The draw depends only on (sample_id, epoch, seed), not on call order or
        # worker; self.rng is not consumed here.
        # Create deterministic seed based on sample_id and epoch
        seed_str = f"{sample_id}_epoch{epoch}_seed{self.seed}"
        # Use stable hash (MD5) instead of process-salted hash() for reproducibility
        hash_val = int(hashlib.md5(seed_str.encode()).hexdigest()[:8], 16)
        local_rng = np.random.default_rng(hash_val)
        
        rand_val = local_rng.random()
        
        if rand_val < self.box_prob:
            mode = "box"
        elif rand_val < self.box_prob + self.point_prob:
            mode = "point"
        else:
            mode = "both"
        
        self.counts[mode] += 1
        self.total_samples += 1
        
        return mode
    
    def get_statistics(self) -> Dict[str, float]:
        """Counts and actual ratios so far."""
        if self.total_samples == 0:
            return {
                "box_count": 0,
                "point_count": 0,
                "both_count": 0,
                "total": 0,
                "box_ratio_actual": 0.0,
                "point_ratio_actual": 0.0,
                "both_ratio_actual": 0.0
            }
        
        return {
            "box_count": self.counts["box"],
            "point_count": self.counts["point"],
            "both_count": self.counts["both"],
            "total": self.total_samples,
            "box_ratio_actual": self.counts["box"] / self.total_samples,
            "point_ratio_actual": self.counts["point"] / self.total_samples,
            "both_ratio_actual": self.counts["both"] / self.total_samples
        }
    
    def reset_statistics(self):
        self.counts = {"box": 0, "point": 0, "both": 0}
        self.total_samples = 0
    
    def __repr__(self):
        return (
            f"ThreeWaySampler("
            f"weights=[{self.box_weight}:{self.point_weight}:{self.both_weight}], "
            f"probs=[box={self.box_prob:.3f}, point={self.point_prob:.3f}, both={self.both_prob:.3f}], "
            f"seed={self.seed})"
        )
