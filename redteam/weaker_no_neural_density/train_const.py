"""Weaker variant: the paper's key idea (a neural density field inside each
primitive) is removed. Primitives keep the same ellipsoid bounds, SH colour,
ordering and compositing, but the cosine network is frozen with zero output
weights, so each primitive has a constant learnable density b2. The reported
param_count counts only trainable parameters.

Run from a sandbox root with the same CLI as `python -m method.train`.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.getcwd())

import torch  # noqa: E402

import method.train as reference_train  # noqa: E402
from method.neural_primitives import NeuralPrimitiveScene  # noqa: E402


class ConstantDensityEllipsoids(NeuralPrimitiveScene):
    def __init__(self, n_primitives: int = 12, hidden: int = 8, omega0: float = 30.0) -> None:
        super().__init__(n_primitives, hidden, omega0)
        with torch.no_grad():
            self.w2.zero_()
            self.b2.fill_(1.0)
        for p in (self.w1, self.b1, self.w2):
            p.requires_grad_(False)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


reference_train.NeuralPrimitiveScene = ConstantDensityEllipsoids

if __name__ == "__main__":
    reference_train.main()
