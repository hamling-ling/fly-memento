"""Tagless S x P mushroom-body memory, beside the membrane-tag prototype.

The first-edition brain and ``brain.nextgen`` are unchanged. This package
implements the owner's 2026-12-25 tagless scheme and the later MTM readout
described in ``docs/TAGLESS_SXP_IMPROVED.md``.
"""

from brain.tagless.model import TaglessBrain, make_tagless_brain

__all__ = ["TaglessBrain", "make_tagless_brain"]
