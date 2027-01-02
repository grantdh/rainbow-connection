"""One uniform film between two media at normal incidence: the Airy formula."""

import cmath
import math


def reflectance(n0, n1, n2, d, lam):
    """The power reflectance of the film, for light arriving from the medium n0. See TASK.md for the conventions."""
    r01 = (n0 - n1) / (n0 + n1)
    r12 = (n1 - n2) / (n1 + n2)
    beta = 2 * math.pi * n1 * d / lam
    phase = cmath.exp(2j * beta)
    r = (r01 + r12 * phase) / (1 + r01 * r12 * phase)
    return float(abs(r) ** 2)
