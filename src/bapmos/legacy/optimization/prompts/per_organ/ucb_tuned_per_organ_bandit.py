"""UCB-Tuned with a separate bandit for each organ (Auer et al., 2002).

Like UCB1, but the exploration term uses the variance of the rewards."""

import numpy as np
from typing import List, Dict, Any
import math


class UCBTunedBandit:
    """UCB-Tuned bandit for one organ.

    UCB(a) = Q(a) + sqrt(ln(t) / N(a) * min(1/4, V(a)))

    Rewards are kept in [0, 1] because the 1/4 bound assumes it. The UCB1 and epsilon bandits
    use the negative MSD instead, so their rewards are not comparable with these."""
    
    def __init__(
        self,
        arms: List[str] = None,
        warmup_blocks: int = 10,
        min_pulls_per_arm: int = 5,
        reward_clip_max: float = 20.0,
        seed: int = 0
    ):
        if arms is None:
            arms = ["box", "point", "both"]
        
        assert len(arms) > 0, "Must have at least one arm"
        assert warmup_blocks >= 0, "warmup_blocks must be non-negative"
        assert min_pulls_per_arm >= 0, "min_pulls_per_arm must be non-negative"
        
        self.arms = arms
        self.n_arms = len(arms)
        self.warmup_blocks = warmup_blocks
        self.min_pulls_per_arm = min_pulls_per_arm
        self.reward_clip_max = reward_clip_max
        self.seed = seed
        
        self.arm_counts = {arm: 0 for arm in arms}  # N_a(t)
        self.arm_rewards = {arm: [] for arm in arms}  # List of rewards per arm
        self.arm_avg_rewards = {arm: 0.0 for arm in arms}  # Q(a)
        self.arm_squared_rewards = {arm: [] for arm in arms}  # For variance calculation
        
        self.total_pulls = 0
        
        self.selection_history = []  # (pull_idx, arm_name)
        self.reward_history = []  # (pull_idx, arm_name, reward)
        
        self.rng = np.random.default_rng(seed)
    
    def select_arm(self) -> str:
        """Arm for the next block.

        Round-robin during warmup, then any arm still below min_pulls_per_arm, then the highest UCB
        with random tie-breaking."""
        total_warmup_pulls = self.warmup_blocks * self.n_arms
        if self.total_pulls < total_warmup_pulls:
            arm_idx = self.total_pulls % self.n_arms
            selected_arm = self.arms[arm_idx]
        else:
            arms_below_min = [arm for arm in self.arms if self.arm_counts[arm] < self.min_pulls_per_arm]
            
            if arms_below_min:
                selected_arm = arms_below_min[0]
            else:
                ucb_values = {}
                
                for arm in self.arms:
                    Q_a = self.arm_avg_rewards[arm]
                    N_a = self.arm_counts[arm]
                    
                    if N_a == 0:
                        ucb_values[arm] = float('inf')
                    else:
                        V_a = self._calculate_variance(arm)
                        
                        # UCB-Tuned formula
                        # sqrt(ln(t)/N(a) * min(1/4, V(a)))
                        exploration_term = math.sqrt(
                            (math.log(self.total_pulls) / N_a) * min(0.25, V_a)
                        )
                        
                        ucb_values[arm] = Q_a + exploration_term
                
                # Select arm with maximum UCB value (random tie-breaking)
                max_value = max(ucb_values.values())
                best_arms = [arm for arm, value in ucb_values.items() if value == max_value]
                
                if len(best_arms) > 1:
                    selected_arm = self.rng.choice(best_arms)
                else:
                    selected_arm = best_arms[0]
        
        # Update state (UCB1-style lifecycle)
        self.total_pulls += 1
        self.arm_counts[selected_arm] += 1

        self.selection_history.append((self.total_pulls, selected_arm))
        
        return selected_arm
    
    def _calculate_variance(self, arm: str) -> float:
        """V(a) = E[r^2] - Q(a)^2 + sqrt(2 ln(t) / N(a)), clamped to [0, 0.25]."""
        N_a = self.arm_counts[arm]
        
        if N_a == 0:
            return 0.25  # Default to max variance
        
        Q_a = self.arm_avg_rewards[arm]
        
        if len(self.arm_squared_rewards[arm]) > 0:
            mean_squared = np.mean(self.arm_squared_rewards[arm])
        else:
            mean_squared = 0.0
        
        # Empirical variance: E[R^2] - E[R]^2
        empirical_variance = mean_squared - (Q_a ** 2)
        
        if self.total_pulls > 1:
            variance_bound = math.sqrt(2 * math.log(self.total_pulls) / N_a)
        else:
            variance_bound = 0.0
        
        # V(a) = empirical_variance + variance_bound
        V_a = empirical_variance + variance_bound
        
        # Clamp to [0, 0.25] (max variance for bounded rewards)
        V_a = max(0.0, min(0.25, V_a))
        
        return V_a
    
    def update_reward(self, arm: str, val_metric: float):
        """Add one block reward for arm: reward = 1 - min(MSD, reward_clip_max) / reward_clip_max."""
        assert arm in self.arms, f"Unknown arm: {arm}"

        clipped_metric = min(max(float(val_metric), 0.0), self.reward_clip_max)
        denom = self.reward_clip_max if self.reward_clip_max > 0 else 1.0
        reward = 1.0 - (clipped_metric / denom)
        
        self.arm_rewards[arm].append(reward)
        self.arm_squared_rewards[arm].append(reward ** 2)
        
        self.arm_avg_rewards[arm] = np.mean(self.arm_rewards[arm])
        
        self.reward_history.append((self.total_pulls, arm, reward))
    
    def get_best_arm(self) -> str:
        """Arm with the highest mean reward."""
        return max(self.arm_avg_rewards, key=self.arm_avg_rewards.get)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Counts, mean rewards, selection rates and variance estimates for logging."""
        total = max(self.total_pulls, 1)
        
        variance_estimates = {}
        for arm in self.arms:
            variance_estimates[arm] = self._calculate_variance(arm)
        
        return {
            "total_pulls": self.total_pulls,
            "arm_counts": self.arm_counts.copy(),
            "arm_avg_rewards": self.arm_avg_rewards.copy(),
            "arm_selection_rates": {arm: self.arm_counts[arm] / total for arm in self.arms},
            "arm_variance_estimates": variance_estimates.copy(),
            "best_arm": self.get_best_arm(),
        }


class UCBTunedPerOrganBandit:
    """One UCBTunedBandit per organ, all with the same settings."""
    
    def __init__(
        self,
        organs: List[str],
        arms: List[str] = None,
        warmup_blocks: int = 10,
        min_pulls_per_arm: int = 5,
        reward_clip_max: float = 20.0,
        seed: int = 0
    ):
        if arms is None:
            arms = ["box", "point", "both"]
        
        assert len(organs) > 0, "Must have at least one organ"
        assert len(arms) > 0, "Must have at least one arm"
        
        self.organs = organs
        self.arms = arms
        self.warmup_blocks = warmup_blocks
        self.min_pulls_per_arm = min_pulls_per_arm
        self.reward_clip_max = reward_clip_max
        self.seed = seed
        
        self.bandits = {}
        for i, organ in enumerate(organs):
            self.bandits[organ] = UCBTunedBandit(
                arms=arms,
                warmup_blocks=warmup_blocks,
                min_pulls_per_arm=min_pulls_per_arm,
                reward_clip_max=reward_clip_max,
                seed=seed + i  # Different seed per organ for diversity
            )
    
    def select_arm(self, organ: str) -> str:
        """Next arm from this organ's bandit."""
        assert organ in self.bandits, f"Unknown organ: {organ}"
        return self.bandits[organ].select_arm()
    
    def update_reward(self, organ: str, arm: str, val_metric: float):
        """Pass the organ's validation MSD (mm) to its bandit."""
        assert organ in self.bandits, f"Unknown organ: {organ}"
        self.bandits[organ].update_reward(arm, val_metric)
    
    def get_best_arms_per_organ(self) -> Dict[str, str]:
        """{organ: best arm}"""
        return {organ: bandit.get_best_arm() for organ, bandit in self.bandits.items()}
    
    def get_statistics_for_organ(self, organ: str) -> Dict[str, Any]:
        """Statistics of one organ."""
        assert organ in self.bandits, f"Unknown organ: {organ}"
        return self.bandits[organ].get_statistics()
    
    def get_all_statistics(self) -> Dict[str, Any]:
        """Per-organ statistics plus totals over all organs."""
        per_organ_stats = {}
        for organ in self.organs:
            per_organ_stats[organ] = self.get_statistics_for_organ(organ)
        
        total_pulls = sum(bandit.total_pulls for bandit in self.bandits.values())
        avg_variance = np.mean([
            stats['arm_variance_estimates'][arm]
            for stats in per_organ_stats.values()
            for arm in self.arms
        ]) if total_pulls > 0 else 0.0
        aggregated = {
            "total_organs": len(self.organs),
            "total_blocks": total_pulls // len(self.organs) if len(self.organs) > 0 else 0,
            "avg_pulls_per_organ": total_pulls / len(self.organs) if len(self.organs) > 0 else 0,
            "avg_variance_estimate": avg_variance,
            "best_arms_per_organ": self.get_best_arms_per_organ().copy(),
            "arm_counts": {organ: per_organ_stats[organ]["arm_counts"].copy() for organ in self.organs},
            "arm_selection_rates": {organ: per_organ_stats[organ]["arm_selection_rates"].copy() for organ in self.organs},
            "arm_avg_rewards": {organ: per_organ_stats[organ]["arm_avg_rewards"].copy() for organ in self.organs},
            "arm_variance_estimates": {organ: per_organ_stats[organ]["arm_variance_estimates"].copy() for organ in self.organs},
        }
        return {
            "per_organ": {k: v.copy() if isinstance(v, dict) else v for k, v in per_organ_stats.items()},
            "aggregated": aggregated
        }
