"""Sanity tests: hand-computed first steps + convergence on f(x)=x^2."""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))
from optimizers import *


def one_step(opt, g=2.0, x=1.0):
    p, gr = {"w": np.array([x])}, {"w": np.array([g])}
    opt.step(p, gr)
    return p["w"][0]


# first step, theta=1, g=2, lr=0.1
assert np.isclose(one_step(SGD(0.1)), 1 - 0.1 * 2)
assert np.isclose(one_step(SGDMomentum(0.1, 0.9)), 1 - 0.1 * (0.1 * 2))          # v=(1-b)g
assert np.isclose(one_step(Adam(0.1)), 1 - 0.1 * 1.0, atol=1e-6)               # m^/sqrt(v^)=1
assert np.isclose(one_step(RMSprop(0.1, 0.9)), 1 - 0.1 * 2 / np.sqrt(0.1 * 4), atol=1e-6)
assert np.isclose(one_step(AdaGrad(0.1)), 1 - 0.1 * 1.0, atol=1e-6)            # g/sqrt(g^2)=1
print("First-step hand-calculation checks: PASSED")

for name, cls in OPTIMIZERS.items():
    lr = 0.05 if name != "SGD+Momentum" else 0.5
    opt, p = cls(lr), {"w": np.array([5.0])}
    for _ in range(300):
        opt.step(p, {"w": 2 * p["w"]})
    print(f"{name:13s} minimise x^2 from x=5 -> x = {p['w'][0]: .6f}")
