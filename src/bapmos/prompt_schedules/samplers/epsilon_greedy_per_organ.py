"""Epsilon-greedy with a separate bandit for each organ (Sutton & Barto, 2018)."""

import numpy as np
from typing import List, Dict, Any


class EpsilonGreedyBandit:
    """Epsilon-greedy bandit for one organ.

    epsilon is multiplied by epsilon_decay after each epsilon-greedy step and never goes below
    epsilon_min (epsilon_decay = 1.0 keeps it constant). reward_clip_max is in mm."""
    
    def __init__(
        self,
        arms: List[str] = None,
        epsilon: float = 0.1,
        epsilon_decay: float = 1.0,
        epsilon_min: float = 0.01,
        warmup_blocks: int = 10,
        min_pulls_per_arm: int = 5,
        reward_clip_max: float = 20.0,
        seed: int = 0
    ):
        if arms is None:
            arms = ["box", "point", "both"]
        
        assert len(arms) > 0, "Must have at least one arm"
        assert 0.0 <= epsilon <= 1.0, "epsilon must be in [0, 1]"
        assert 0.0 <= epsilon_min <= 1.0, "epsilon_min must be in [0, 1]"
        assert 0.0 < epsilon_decay <= 1.0, "epsilon_decay must be in (0, 1]"
        assert warmup_blocks >= 0, "warmup_blocks must be non-negative"
        assert min_pulls_per_arm >= 0, "min_pulls_per_arm must be non-negative"
        
        self.arms = arms
        self.n_arms = len(arms)
        self.epsilon_initial = epsilon
        self.epsilon = epsilon  # Current epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.warmup_blocks = warmup_blocks  # Blocks per arm during warmup
        self.min_pulls_per_arm = min_pulls_per_arm
        self.reward_clip_max = reward_clip_max
        self.seed = seed
        
        self.arm_counts = {arm: 0 for arm in arms}  # N_a(t)
        self.arm_rewards = {arm: [] for arm in arms}  # List of rewards per arm
        self.arm_avg_rewards = {arm: 0.0 for arm in arms}  # Average reward per arm
        
        self.total_pulls = 0
        self.current_arm = None
        
        self.selection_history = []  # (pull_idx, arm_name, was_exploration)
        self.reward_history = []  # (pull_idx, arm_name, reward)
        
        self.rng = np.random.default_rng(seed)
    
    def select_arm(self) -> str:
        """Arm for the next block.

        Round-robin during warmup, then any arm still below min_pulls_per_arm, then a random arm
        with probability epsilon and the best arm otherwise."""
        was_exploration = False
        
        total_warmup_pulls = self.warmup_blocks * self.n_arms
        if self.total_pulls < total_warmup_pulls:
            arm_idx = self.total_pulls % self.n_arms
            selected_arm = self.arms[arm_idx]
            was_exploration = True
        else:
            arms_below_min = [arm for arm in self.arms if self.arm_counts[arm] < self.min_pulls_per_arm]
            
            if arms_below_min:
                selected_arm = arms_below_min[0]
                was_exploration = True
            else:
                # Epsilon-greedy selection
                if self.rng.random() < self.epsilon:
                    selected_arm = self.rng.choice(self.arms)
                    was_exploration = True
                else:
                    selected_arm = max(self.arm_avg_rewards, key=self.arm_avg_rewards.get)
                    was_exploration = False
                
                # Decay epsilon multiplicatively, floored at epsilon_min. Only
                # epsilon-greedy steps decay it; warmup and forced pulls do not.
                self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        
        self.current_arm = selected_arm
        self.total_pulls += 1
        self.arm_counts[selected_arm] += 1
        
        self.selection_history.append((self.total_pulls, selected_arm, was_exploration))
        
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
    
    def get_statistics(self) -> Dict[str, Any]:
        """Counts, mean rewards, current epsilon and exploration rate for logging."""
        if self.total_pulls == 0:
            selection_rates = {arm: 0.0 for arm in self.arms}
            exploration_rate = 0.0
        else:
            selection_rates = {
                arm: count / self.total_pulls
                for arm, count in self.arm_counts.items()
            }
            # Compute actual exploration rate from history
            n_explorations = sum(1 for _, _, was_exp in self.selection_history if was_exp)
            exploration_rate = n_explorations / self.total_pulls
        
        return {
            "total_pulls": self.total_pulls,
            "arm_counts": dict(self.arm_counts),
            "arm_avg_rewards": dict(self.arm_avg_rewards),
            "arm_selection_rates": selection_rates,
            "current_arm": self.current_arm,
            "current_epsilon": self.epsilon,
            "exploration_rate": exploration_rate
        }
    
    def get_best_arm(self) -> str:
        """Arm with the highest mean reward."""
        if self.total_pulls == 0:
            return self.arms[0]  # Default
        
        return max(self.arm_avg_rewards, key=self.arm_avg_rewards.get)
    
    def __repr__(self):
        return (
            f"EpsilonGreedyBandit("
            f"arms={self.arms}, "
            f"epsilon={self.epsilon:.4f}, "
            f"total_pulls={self.total_pulls})"
        )


class EpsilonGreedyPerOrganBandit:
    """One EpsilonGreedyBandit per organ, same settings but different seeds."""
    
    def __init__(
        self,
        organs: List[str],
        arms: List[str] = None,
        epsilon: float = 0.1,
        epsilon_decay: float = 1.0,
        epsilon_min: float = 0.01,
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
        
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.warmup_blocks = warmup_blocks
        self.min_pulls_per_arm = min_pulls_per_arm
        self.reward_clip_max = reward_clip_max
        self.seed = seed
        
        self.bandits = {}
        for i, organ in enumerate(organs):
            # Use different seed for each organ to avoid synchronization
            organ_seed = seed + i
            self.bandits[organ] = EpsilonGreedyBandit(
                arms=arms,
                epsilon=epsilon,
                epsilon_decay=epsilon_decay,
                epsilon_min=epsilon_min,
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
        """Per-organ statistics plus totals over all organs."""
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
        
        avg_epsilon = np.mean([self.bandits[organ].epsilon for organ in self.organs])
        
        total_exploration_rate = 0.0
        for organ in self.organs:
            total_exploration_rate += per_organ[organ]["exploration_rate"]
        avg_exploration_rate = total_exploration_rate / self.n_organs if self.n_organs > 0 else 0.0
        
        return {
            "total_pulls": self.total_pulls,
            "per_organ": per_organ,
            "aggregated": {
                "arm_counts": dict(aggregated_arm_counts),
                "arm_avg_rewards": dict(aggregated_avg_rewards),
                "arm_selection_rates": dict(aggregated_selection_rates),
                "avg_epsilon": avg_epsilon,
                "avg_exploration_rate": avg_exploration_rate,
                "total_blocks": self.total_pulls  # For trainer compatibility
            }
        }
    
    def get_best_arms_per_organ(self) -> Dict[str, str]:
        """{organ: best arm}"""
        return {organ: self.get_best_arm(organ) for organ in self.organs}
    
    def __repr__(self):
        avg_epsilon = np.mean([self.bandits[organ].epsilon for organ in self.organs])
        return (
            f"EpsilonGreedyPerOrganBandit("
            f"organs={len(self.organs)}, "
            f"arms={self.arms}, "
            f"avg_epsilon={avg_epsilon:.4f}, "
            f"warmup_blocks={self.warmup_blocks}, "
            f"total_pulls={self.total_pulls})"
        )
