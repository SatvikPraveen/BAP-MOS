"""Epsilon-greedy with a decay schedule and a separate bandit for each organ.

Schedules, with s = decay step:
    exponential  e0 * rate^s
    linear       e0 - rate * s
    inverse      e0 / (1 + rate * s)
    step         e0 * rate^floor(s / step_size)
    cosine       cosine annealing from e0 to e_end over decay_steps
All are clamped to [epsilon_end, epsilon_start]."""

import numpy as np
from typing import List, Dict, Any, Literal
import math


class EpsilonDecayBandit:
    """Epsilon-decay bandit for one organ.

    decay_rate is worked out from epsilon_start, epsilon_end and decay_steps when not given.
    step_size is only used by the step schedule. reward_clip_max is in mm."""
    
    def __init__(
        self,
        arms: List[str] = None,
        epsilon_start: float = 0.3,
        epsilon_end: float = 0.01,
        decay_schedule: Literal["exponential", "linear", "inverse", "step", "cosine"] = "exponential",
        decay_steps: int = 1000,
        decay_rate: float = None,
        step_size: int = 100,
        warmup_blocks: int = 10,
        min_pulls_per_arm: int = 5,
        reward_clip_max: float = 20.0,
        seed: int = 0
    ):
        if arms is None:
            arms = ["box", "point", "both"]
        
        assert len(arms) > 0, "Must have at least one arm"
        assert 0.0 <= epsilon_start <= 1.0, "epsilon_start must be in [0, 1]"
        assert 0.0 <= epsilon_end <= 1.0, "epsilon_end must be in [0, 1]"
        assert epsilon_end <= epsilon_start, "epsilon_end must be <= epsilon_start"
        assert decay_schedule in ["exponential", "linear", "inverse", "step", "cosine"], \
            f"Unknown decay schedule: {decay_schedule}"
        
        self.arms = arms
        self.n_arms = len(arms)
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon = epsilon_start  # Current epsilon
        self.decay_schedule = decay_schedule
        self.decay_steps = decay_steps
        self.step_size = step_size
        self.warmup_blocks = warmup_blocks
        self.min_pulls_per_arm = min_pulls_per_arm
        self.reward_clip_max = reward_clip_max
        self.seed = seed
        
        # Compute decay rate if not provided
        if decay_rate is None:
            if decay_schedule == "exponential":
                # decay_rate such that epsilon_start * rate^decay_steps = epsilon_end
                if epsilon_end > 0:
                    self.decay_rate = (epsilon_end / epsilon_start) ** (1 / decay_steps)
                else:
                    self.decay_rate = 0.99  # Default fallback
            elif decay_schedule == "linear":
                # Linear decrease over decay_steps
                self.decay_rate = (epsilon_start - epsilon_end) / decay_steps
            elif decay_schedule == "inverse":
                # Inverse schedule rate
                self.decay_rate = 0.001  # Default
            elif decay_schedule == "step":
                # Step decay factor
                self.decay_rate = 0.5  # Halve epsilon at each step
            else:  # cosine
                self.decay_rate = None  # Not used for cosine
        else:
            self.decay_rate = decay_rate
        
        self.arm_counts = {arm: 0 for arm in arms}
        self.arm_rewards = {arm: [] for arm in arms}
        self.arm_avg_rewards = {arm: 0.0 for arm in arms}
        
        self.total_pulls = 0
        self.decay_step = 0  # Step counter for decay (post-warmup)
        self.current_arm = None
        
        self.selection_history = []  # (pull_idx, arm_name, was_exploration, epsilon)
        self.reward_history = []  # (pull_idx, arm_name, reward)
        self.epsilon_history = [epsilon_start]  # Track epsilon over time
        
        self.rng = np.random.default_rng(seed)
    
    def _compute_epsilon(self, step: int) -> float:
        """Epsilon at a decay step (0 = first step after warmup)."""
        if self.decay_schedule == "exponential":
            # ε(t) = max(ε_end, ε_start * decay_rate^t)
            epsilon = self.epsilon_start * (self.decay_rate ** step)
            
        elif self.decay_schedule == "linear":
            # ε(t) = max(ε_end, ε_start - decay_rate * t)
            epsilon = self.epsilon_start - self.decay_rate * step
            
        elif self.decay_schedule == "inverse":
            # ε(t) = max(ε_end, ε_start / (1 + decay_rate * t))
            epsilon = self.epsilon_start / (1.0 + self.decay_rate * step)
            
        elif self.decay_schedule == "step":
            # ε(t) = ε_start * decay_rate^floor(t / step_size)
            num_drops = step // self.step_size
            epsilon = self.epsilon_start * (self.decay_rate ** num_drops)
            
        elif self.decay_schedule == "cosine":
            # Cosine annealing: ε(t) = ε_end + 0.5 * (ε_start - ε_end) * (1 + cos(π * t / T))
            if step >= self.decay_steps:
                epsilon = self.epsilon_end
            else:
                cosine_factor = 0.5 * (1.0 + math.cos(math.pi * step / self.decay_steps))
                epsilon = self.epsilon_end + (self.epsilon_start - self.epsilon_end) * cosine_factor
        else:
            epsilon = self.epsilon_start  # Fallback
        
        # Clamp to [epsilon_end, epsilon_start]
        return max(self.epsilon_end, min(self.epsilon_start, epsilon))
    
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
                # Epsilon-greedy selection with decaying epsilon
                if self.rng.random() < self.epsilon:
                    selected_arm = self.rng.choice(self.arms)
                    was_exploration = True
                else:
                    selected_arm = max(self.arm_avg_rewards, key=self.arm_avg_rewards.get)
                    was_exploration = False
                
                # Update epsilon according to decay schedule. decay_step only
                # advances on epsilon-greedy steps (not warmup or forced pulls),
                # so the schedule starts once every arm has its minimum pulls.
                self.decay_step += 1
                self.epsilon = self._compute_epsilon(self.decay_step)
        
        self.current_arm = selected_arm
        self.total_pulls += 1
        self.arm_counts[selected_arm] += 1
        
        self.selection_history.append((self.total_pulls, selected_arm, was_exploration, self.epsilon))
        self.epsilon_history.append(self.epsilon)
        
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
        """Counts, mean rewards and epsilon decay progress for logging."""
        if self.total_pulls == 0:
            selection_rates = {arm: 0.0 for arm in self.arms}
            exploration_rate = 0.0
        else:
            selection_rates = {
                arm: count / self.total_pulls
                for arm, count in self.arm_counts.items()
            }
            # Compute actual exploration rate from history
            n_explorations = sum(1 for _, _, was_exp, _ in self.selection_history if was_exp)
            exploration_rate = n_explorations / self.total_pulls
        
        return {
            "total_pulls": self.total_pulls,
            "decay_step": self.decay_step,
            "arm_counts": dict(self.arm_counts),
            "arm_avg_rewards": dict(self.arm_avg_rewards),
            "arm_selection_rates": dict(selection_rates),
            "current_arm": self.current_arm,
            "current_epsilon": self.epsilon,
            "epsilon_start": self.epsilon_start,
            "epsilon_end": self.epsilon_end,
            "decay_schedule": self.decay_schedule,
            "exploration_rate": exploration_rate,
            "epsilon_progress": self.decay_step / self.decay_steps if self.decay_steps > 0 else 0.0
        }
    
    def get_best_arm(self) -> str:
        """Arm with the highest mean reward."""
        if self.total_pulls == 0:
            return self.arms[0]  # Default
        
        return max(self.arm_avg_rewards, key=self.arm_avg_rewards.get)
    
    def __repr__(self):
        return (
            f"EpsilonDecayBandit("
            f"arms={self.arms}, "
            f"schedule={self.decay_schedule}, "
            f"ε={self.epsilon:.4f}, "
            f"pulls={self.total_pulls})"
        )


class EpsilonDecayPerOrganBandit:
    """One EpsilonDecayBandit per organ, same settings but different seeds."""
    
    def __init__(
        self,
        organs: List[str],
        arms: List[str] = None,
        epsilon_start: float = 0.3,
        epsilon_end: float = 0.01,
        decay_schedule: Literal["exponential", "linear", "inverse", "step", "cosine"] = "exponential",
        decay_steps: int = 1000,
        decay_rate: float = None,
        step_size: int = 100,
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
        
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.decay_schedule = decay_schedule
        self.decay_steps = decay_steps
        self.decay_rate = decay_rate
        self.step_size = step_size
        self.warmup_blocks = warmup_blocks
        self.min_pulls_per_arm = min_pulls_per_arm
        self.reward_clip_max = reward_clip_max
        self.seed = seed
        
        self.bandits = {}
        for i, organ in enumerate(organs):
            # Use different seed for each organ to avoid synchronization
            organ_seed = seed + i
            self.bandits[organ] = EpsilonDecayBandit(
                arms=arms,
                epsilon_start=epsilon_start,
                epsilon_end=epsilon_end,
                decay_schedule=decay_schedule,
                decay_steps=decay_steps,
                decay_rate=decay_rate,
                step_size=step_size,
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
        
        avg_decay_progress = np.mean([
            per_organ[organ]["epsilon_progress"] for organ in self.organs
        ])
        
        return {
            "total_pulls": self.total_pulls,
            "per_organ": per_organ,
            "aggregated": {
                "arm_counts": dict(aggregated_arm_counts),
                "arm_avg_rewards": dict(aggregated_avg_rewards),
                "arm_selection_rates": dict(aggregated_selection_rates),
                "avg_epsilon": avg_epsilon,
                "epsilon_start": self.epsilon_start,
                "epsilon_end": self.epsilon_end,
                "decay_schedule": self.decay_schedule,
                "avg_exploration_rate": avg_exploration_rate,
                "avg_decay_progress": avg_decay_progress,
                "total_blocks": self.total_pulls  # For trainer compatibility
            }
        }
    
    def get_best_arms_per_organ(self) -> Dict[str, str]:
        """{organ: best arm}"""
        return {organ: self.get_best_arm(organ) for organ in self.organs}
    
    def __repr__(self):
        avg_epsilon = np.mean([self.bandits[organ].epsilon for organ in self.organs])
        return (
            f"EpsilonDecayPerOrganBandit("
            f"organs={len(self.organs)}, "
            f"arms={self.arms}, "
            f"schedule={self.decay_schedule}, "
            f"avg_ε={avg_epsilon:.4f}, "
            f"pulls={self.total_pulls})"
        )
