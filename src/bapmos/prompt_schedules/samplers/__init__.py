"""Samplers that pick box, point or both: fixed ratios, UCB1 and epsilon policies."""

import io
import pickle

from bapmos.prompt_schedules.samplers.box_point import BoxPointSampler
from bapmos.prompt_schedules.samplers.epsilon_decay_per_organ import EpsilonDecayBandit, EpsilonDecayPerOrganBandit
from bapmos.prompt_schedules.samplers.epsilon_greedy_per_organ import EpsilonGreedyBandit, EpsilonGreedyPerOrganBandit
from bapmos.prompt_schedules.samplers.three_way import ThreeWaySampler
from bapmos.prompt_schedules.samplers.ucb1_global import UCB1Bandit
from bapmos.prompt_schedules.samplers.ucb1_per_organ import UCB1PerOrganBandit
from bapmos.prompt_schedules.samplers.ucb_tuned_per_organ import UCBTunedBandit, UCBTunedPerOrganBandit

SAMPLERS = {
    c.__name__: c
    for c in (
        BoxPointSampler,
        ThreeWaySampler,
        UCB1Bandit,
        UCB1PerOrganBandit,
        EpsilonGreedyBandit,
        EpsilonGreedyPerOrganBandit,
        EpsilonDecayBandit,
        EpsilonDecayPerOrganBandit,
        UCBTunedBandit,
        UCBTunedPerOrganBandit,
    )
}


class _SamplerUnpickler(pickle.Unpickler):
    # a checkpoint names the module its sampler was in when it was saved, so go by the class name
    def find_class(self, module, name):
        if module.startswith("bapmos.") and name in SAMPLERS:
            return SAMPLERS[name]
        return super().find_class(module, name)


def load_sampler(data: bytes):
    """Read the sampler saved in a checkpoint (`sampler_state`)."""
    return _SamplerUnpickler(io.BytesIO(data)).load()
