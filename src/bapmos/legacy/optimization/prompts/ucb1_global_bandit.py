"""UCB1 bandit over the prompt types (Auer et al., 2002, Machine Learning 47, 235-256).

One arm is held for a whole training block, then validation MSD gives its reward."""

import numpy as np
from typing import List, Dict
import math


class UCB1Bandit:
    """One UCB1 bandit over box / point / both.

    exploration_constant is c in Q(a) + c * sqrt(ln(t) / N(a)).
    warmup_blocks is the number of round-robin blocks per arm before UCB starts.
    reward_clip_max is in mm."""
    
    def __init__(
        self,
        arms: List[str] = None,
        exploration_constant: float = 2.0,
        warmup_blocks: int = 10,
        min_pulls_per_arm: int = 5,
        reward_clip_max: float = 20.0,
        seed: int = 0
    ):
        if arms is None:
            arms = ["box", "point", "both"]
        
        assert len(arms) > 0, "Must have at least one arm"
        assert exploration_constant > 0, "exploration_constant must be positive"
        assert warmup_blocks >= 0, "warmup_blocks must be non-negative"
        assert min_pulls_per_arm >= 0, "min_pulls_per_arm must be non-negative"
        
        self.arms = arms
        self.n_arms = len(arms)
        self.exploration_constant = exploration_constant
        self.warmup_blocks = warmup_blocks  # Blocks per arm during warmup
        self.min_pulls_per_arm = min_pulls_per_arm  # Minimum guaranteed pulls
        self.reward_clip_max = reward_clip_max  # Clip MSD to prevent noise spikes
        self.seed = seed
        
        self.arm_counts = {arm: 0 for arm in arms}  # N_a(t)
        self.arm_rewards = {arm: [] for arm in arms}  # List of rewards per arm
        self.arm_avg_rewards = {arm: 0.0 for arm in arms}  # Average reward per arm
        
        self.total_pulls = 0
        self.current_arm = None
        
        self.selection_history = []  # (pull_idx, arm_name)
        self.reward_history = []  # (pull_idx, arm_name, reward)
        
        self.rng = np.random.default_rng(seed)
    
    def select_arm(self) -> str:
        """Arm for the next block.

        Round-robin during warmup, then any arm still below min_pulls_per_arm, then the highest
        Q(a) + c * sqrt(ln(t) / N(a)) with random tie-breaking."""
        total_warmup_pulls = self.warmup_blocks * self.n_arms
        if self.total_pulls < total_warmup_pulls:
            arm_idx = self.total_pulls % self.n_arms
            selected_arm = self.arms[arm_idx]
        else:
            arms_below_min = [arm for arm in self.arms if self.arm_counts[arm] < self.min_pulls_per_arm]
            
            if arms_below_min:
                selected_arm = arms_below_min[0]  # Could also random.choice()
            else:
                ucb_values = {}
                
                for arm in self.arms:
                    Q_a = self.arm_avg_rewards[arm]
                    
                    N_a = self.arm_counts[arm]
                    
                    # UCB term: c * sqrt(ln(t) / N_a(t))
                    if N_a == 0:
                        # Should not happen after warmup, but handle gracefully
                        ucb_term = float('inf')
                    else:
                        # Defensive: ensure t >= 1 to avoid log(0)
                        t = max(self.total_pulls, 1)
                        ucb_term = self.exploration_constant * math.sqrt(
                            math.log(t) / N_a
                        )
                    
                    ucb_values[arm] = Q_a + ucb_term
                
                # Select arm with maximum UCB value (random tie-breaking)
                max_value = max(ucb_values.values())
                best_arms = [arm for arm, value in ucb_values.items() if value == max_value]
                
                if len(best_arms) > 1:
                    selected_arm = self.rng.choice(best_arms)
                else:
                    selected_arm = best_arms[0]
        
        # Update state. N_a(t) and t are incremented at selection time, before the
        # block's reward arrives, so Q(a) may lag N_a(t) by one pull.
        self.current_arm = selected_arm
        self.total_pulls += 1
        self.arm_counts[selected_arm] += 1
        
        self.selection_history.append((self.total_pulls, selected_arm))
        
        return selected_arm
    
    def update_reward(self, arm: str, val_metric: float):
        """Add one block reward for arm: reward = -min(MSD, reward_clip_max)."""
        assert arm in self.arms, f"Unknown arm: {arm}"
        
        # Clip MSD to prevent outliers from dominating
        clipped_metric = min(val_metric, self.reward_clip_max)
        
        # Reward = negative metric (maximize reward = minimize metric)
        reward = -clipped_metric
        
        self.arm_rewards[arm].append(reward)
        self.arm_avg_rewards[arm] = np.mean(self.arm_rewards[arm])
        
        self.reward_history.append((self.total_pulls, arm, reward))
    
    def get_statistics(self) -> Dict:
        """Counts, mean rewards and selection rates for logging."""
        if self.total_pulls == 0:
            arm_selection_rates = {arm: 0.0 for arm in self.arms}
        else:
            arm_selection_rates = {
                arm: count / self.total_pulls
                for arm, count in self.arm_counts.items()
            }
        
        return {
            "total_pulls": self.total_pulls,
            "arm_counts": self.arm_counts.copy(),
            "arm_avg_rewards": self.arm_avg_rewards.copy(),
            "arm_selection_rates": arm_selection_rates,
            "current_arm": self.current_arm
        }
    
    def get_best_arm(self) -> str:
        """Arm with the highest mean reward."""
        return max(self.arm_avg_rewards, key=self.arm_avg_rewards.get)
    
    def __repr__(self):
        return (
            f"UCB1Bandit("
            f"arms={self.arms}, "
            f"c={self.exploration_constant}, "
            f"warmup_blocks={self.warmup_blocks}, "
            f"min_pulls={self.min_pulls_per_arm}, "
            f"total_pulls={self.total_pulls})"
        )
