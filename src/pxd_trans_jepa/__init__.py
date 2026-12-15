"""Transition JEPA on a frozen electro-atomic PxD-World model."""

from .alignment import Alignment, align_states, aligned_atoms, remove_acoustic_translation
from .intent_operator import (
    INTACTCoupler,
    IntentBuilder,
    IsomorphicIntentOperator,
    TransitionOutput,
    TransitionProjector,
)
from .oracle import ElectroAtomicState, FrozenPxDOracle
from .rollout import TransitionPathResult, compare_with_ase_neb, rollout_transition_path
from .trainer import TransJEPATrainer, variational_mep_loss

__version__ = "0.2.0"

__all__ = [
    "Alignment",
    "ElectroAtomicState",
    "FrozenPxDOracle",
    "INTACTCoupler",
    "IntentBuilder",
    "IsomorphicIntentOperator",
    "TransJEPATrainer",
    "TransitionOutput",
    "TransitionPathResult",
    "TransitionProjector",
    "align_states",
    "aligned_atoms",
    "compare_with_ase_neb",
    "remove_acoustic_translation",
    "rollout_transition_path",
    "variational_mep_loss",
]
