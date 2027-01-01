"""UCB1 with a separate bandit for each organ."""

import numpy as np
from typing import List, Dict, Any
from bapmos.legacy.optimization.prompts.ucb1_global_bandit import UCB1Bandit


class UCB1PerOrganBandit:
    """One UCB1Bandit per organ, all with the same settings.

    Each bandit gets its own seed so that the organs do not explore in step."""
    
    def __init__(
        self,
        organs: List[str],
        arms: List[str] = None,
        exploration_constant: float = 2.0,
        warmup_blocks: int = 10,
        min_pulls_per_arm: int = 5,
        reward_clip_max: float = 20.0,
        seed: int = 0
    ):
        assert len(organs) > 0, "Must provide at least one organ"
        
        if arms is None:
            arms = ["box", "point", "both"]
        
        self.organs = organs
        self.n_organs = len(organs)
        self.arms = arms
        self.n_arms = len(arms)
        
        self.exploration_constant = exploration_constant
        self.warmup_blocks = warmup_blocks
        self.min_pulls_per_arm = min_pulls_per_arm
        self.reward_clip_max = reward_clip_max
        self.seed = seed
        
        self.bandits = {}
        for i, organ in enumerate(organs):
            # Use different seed for each organ to avoid synchronization
            organ_seed = seed + i
            self.bandits[organ] = UCB1Bandit(
                arms=arms,
                exploration_constant=exploration_constant,
                warmup_blocks=warmup_blocks,
                min_pulls_per_arm=min_pulls_per_arm,
                reward_clip_max=reward_clip_max,
                seed=organ_seed
            )
        
        self.total_pulls = 0  # Total across all organs
        self.current_arms = {organ: None for organ in organs}
    
    def select_arm(self, organ: str) -> str:
        """Next arm from this organ's bandit."""
        assert organ in self.organs, f"Unknown organ: {organ}"
        
        selected_arm = self.bandits[organ].select_arm()
        self.current_arms[organ] = selected_arm
        self.total_pulls += 1
        
        return selected_arm
    
    def update_reward(self, organ: str, arm: str, val_metric: float):
        """Pass the organ's validation MSD (mm) to its bandit."""
        assert organ in self.organs, f"Unknown organ: {organ}"
        
        self.bandits[organ].update_reward(arm, val_metric)
    
    def get_organ_statistics(self, organ: str) -> Dict[str, Any]:
        """Statistics of one organ."""
        assert organ in self.organs, f"Unknown organ: {organ}"
        return self.bandits[organ].get_statistics()
    
    def get_best_arm(self, organ: str) -> str:
        """Arm with the highest mean reward for one organ."""
        assert organ in self.organs, f"Unknown organ: {organ}"
        return self.bandits[organ].get_best_arm()
    
    def get_all_statistics(self) -> Dict[str, Any]:
        """Per-organ statistics plus totals over all organs.

        total_pulls sums the selections of every organ, so it is not the number of blocks."""
        per_organ = {}
        for organ in self.organs:
            per_organ[organ] = self.get_organ_statistics(organ)
        
        aggregated_arm_counts = {arm: 0 for arm in self.arms}
        aggregated_arm_rewards = {arm: [] for arm in self.arms}
        
        for organ in self.organs:
            stats = per_organ[organ]
            for arm in self.arms:
                aggregated_arm_counts[arm] += stats["arm_counts"][arm]
                if len(self.bandits[organ].arm_rewards[arm]) > 0:
                    aggregated_arm_rewards[arm].extend(self.bandits[organ].arm_rewards[arm])
        
        aggregated_avg_rewards = {}
        for arm in self.arms:
            if len(aggregated_arm_rewards[arm]) > 0:
                aggregated_avg_rewards[arm] = np.mean(aggregated_arm_rewards[arm])
            else:
                aggregated_avg_rewards[arm] = 0.0
        
        if self.total_pulls > 0:
            aggregated_selection_rates = {
                arm: count / self.total_pulls
                for arm, count in aggregated_arm_counts.items()
            }
        else:
            aggregated_selection_rates = {arm: 0.0 for arm in self.arms}
        
        return {
            "total_pulls": self.total_pulls,
            "per_organ": per_organ,
            "aggregated": {
                "arm_counts": aggregated_arm_counts,
                "arm_avg_rewards": aggregated_avg_rewards,
                "arm_selection_rates": aggregated_selection_rates,
                "total_blocks": self.total_pulls  # For trainer compatibility
            }
        }
    
    def get_best_arms_per_organ(self) -> Dict[str, str]:
        """{organ: best arm}"""
        return {organ: self.get_best_arm(organ) for organ in self.organs}
    
    def __repr__(self):
        return (
            f"UCB1PerOrganBandit("
            f"organs={len(self.organs)}, "
            f"arms={self.arms}, "
            f"c={self.exploration_constant}, "
            f"warmup_blocks={self.warmup_blocks}, "
            f"total_pulls={self.total_pulls})"
        )
