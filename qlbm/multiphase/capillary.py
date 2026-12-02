"""Optional reversible link-paired capillary-force construction."""

from fractions import Fraction

import numpy as np

from .lattice import C19, W19


def paired_face_acceleration(t, alpha, chemical_potential, density):
    r"""Build the fixed-point D3Q19 paired-face capillary acceleration.

    For each valid closed-domain link from ``x`` to ``x+c``, the contribution
    at ``x`` is

    ``6 w_c c (alpha[x+c]-alpha[x]) (mu[x+c]+mu[x]) / (2 (rho[x+c]+rho[x]))``.

    The face chemical potential and density are symmetric averages/sums. The
    formula is the reversible, rounded-register realization of the paired-face
    candidate already available in the independent floating-point reference.
    Exterior links contribute zero.
    """
    components = [[], [], []]
    cells = np.arange(t.n, dtype=np.int32)
    for direction, weight in zip(C19[1:], W19[1:], strict=True):
        neighbor_pos = t.positions + direction[::-1]
        valid = ((neighbor_pos >= 0) & (neighbor_pos < t.shape)).all(axis=1)
        mask = np.where(valid, cells, -1).astype(np.int32)

        alpha_jump = t.sub(t.neighbour(alpha, direction), alpha)
        chemical_sum = t.add(
            chemical_potential,
            t.neighbour(chemical_potential, direction),
        )
        numerator = t.route(t.mul(alpha_jump, chemical_sum), mask)
        density_sum = t.add(density, t.neighbour(density, direction))
        link = t.div(numerator, density_sum)

        # 6*w*(mu_x + mu_y)/2 = 3*w*(mu_x + mu_y).
        denominator = 18 if np.count_nonzero(direction) == 1 else 36
        for axis, sign in enumerate(direction):
            if sign:
                coefficient = Fraction(3 * int(sign), denominator)
                components[axis].append(t.scale(link, coefficient))

    return [t.add(*terms) if terms else t.constant(0) for terms in components]
