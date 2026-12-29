"""Tagless S x P mushroom-body memory, beside the membrane-tag prototype.

The first-edition brain and ``brain.nextgen`` are unchanged. This package
implements the owner's tagless scheme. The current equations follow
``docs/TAGLESS_SXP_1226.md``.
"""

from brain.tagless.model import TaglessBrain, make_tagless_brain

__all__ = ["TaglessBrain", "make_tagless_brain"]
