"""Membrane-potential and synaptic-tag mushroom body, beside the first model.

The first-edition brain in ``brain.brain`` is unchanged. This package is the
next model described in ``docs/MEMBRANE_TAG_MODEL.md``.
"""

from brain.nextgen.brain import NextBrain, make_next_brain
from brain.nextgen.robot_adapter import NextBrainAdapter, make_next_adapter

__all__ = ["NextBrain", "NextBrainAdapter", "make_next_adapter", "make_next_brain"]
