"""Which loss each method uses.

kervadec  BAP-MOS, with SAM or MedSAM weights: CE + Dice + boundary
ce_dice   everything else: baselines, fixed prompts, ratios and policies

nnU-Net keeps its own Dice + CE.
"""

from __future__ import annotations

from typing import Any, Dict

BAPMOS_METHOD_LOSS_MODE = "kervadec"
NON_METHOD_LOSS_MODE = "ce_dice"

_DEFAULT_KERVADEC = {
    "alpha_start": 1.0,
    "alpha_end": 0.5,
    "alpha_schedule": "linear",
}


def force_bapmos_method_kervadec_loss(config: Dict[str, Any]) -> Dict[str, Any]:
    """Pin BAP-MOS method configs to Kervadec-style decoder loss."""
    training = config.setdefault("training", {})
    training["loss_mode"] = BAPMOS_METHOD_LOSS_MODE
    kerv = training.setdefault("kervadec", {})
    if not isinstance(kerv, dict):
        training["kervadec"] = dict(_DEFAULT_KERVADEC)
    else:
        for key, val in _DEFAULT_KERVADEC.items():
            kerv.setdefault(key, val)
    return config


def force_non_method_ce_dice_loss(config: Dict[str, Any]) -> Dict[str, Any]:
    """Pin non-method / baseline configs to regional CE+Dice (never Kervadec)."""
    training = config.setdefault("training", {})
    training["loss_mode"] = NON_METHOD_LOSS_MODE
    training.pop("kervadec", None)
    return config


# old name, still used by the baselines
force_external_baseline_ce_dice_loss = force_non_method_ce_dice_loss
