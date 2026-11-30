"""Project the spherical capillary force onto the closed-link pressure-gradient range."""

import argparse
from pathlib import Path

import numpy as np
from milestone38.dam_break import write_status
from milestone38.reference import C, W, derivatives
from scipy.sparse import coo_matrix, vstack
from scipy.sparse.linalg import lsmr
from qlbm.multiphase import Physics
from .balanced_pressure import droplet


def spherical(n):
    """Use cubic symmetry and a density-weighted least-squares pressure."""
    cfg = Physics(xi=n / 8, sigma=2.5e-6 * n / 16, gravity=0)
    shape = (n,) * 3
    coords = np.indices(shape)
    radius = np.sqrt(np.sum((coords + 0.5 - n / 2) ** 2, axis=0))
    a = (1 - np.tanh(2 * (radius - n / 4) / cfg.xi)) / 2
    rho = a + (1 - a) / cfg.ratio
    grad, lap = derivatives(a)
    mu = (
        48 * cfg.sigma / cfg.xi * a * (a - 1) * (a - 0.5)
        - 1.5 * cfg.sigma * cfg.xi * lap
    )
    force = mu * grad / rho
    shells = np.sort(np.abs(2 * coords.reshape(3, -1).T + 1 - n), axis=1)
    _, rep, classes, count = np.unique(
        shells, axis=0, return_inverse=True, return_index=True, return_counts=True
    )
    classes = classes.ravel().reshape(shape)
    groups = len(count)
    weights = np.sqrt(rho.ravel()[rep] * count)
    row = []
    col = []
    coeff = []
    face = np.zeros((groups, 3))
    constant = np.zeros_like(face)
    for g, flat in enumerate(rep):
        cell = np.unravel_index(flat, shape)
        for c, w in zip(C[1:], W[1:], strict=True):
            src = tuple(np.asarray(cell) - c[::-1])
            if any(v < 0 or v >= n for v in src):
                continue
            v = 6 * w * c / (rho[cell] + rho[src])
            da = a[src] - a[cell]
            face[g] -= v * da * (mu[src] + mu[cell]) / 2
            constant[g] -= v * da
            for axis in np.flatnonzero(c):
                row.extend((3 * g + axis, 3 * g + axis))
                col.extend((classes[src], g))
                coeff.extend((v[axis], -v[axis]))
    G = coo_matrix((coeff, (row, col)), shape=(3 * groups, groups)).tocsr()
    check = float(abs((G @ a.ravel()[rep]).reshape(-1, 3) + constant).max())
    if check > 1e-10:
        raise ArithmeticError("constant chemical-potential balance")
    A = G.multiply(np.repeat(weights, 3)[:, None]).tocsr()
    pin = coo_matrix(([1.0], ([0], [int(classes[0, 0, 0])])), shape=(1, groups))
    A = vstack([A, pin]).tocsr()
    norms = np.sqrt(np.asarray(A.power(2).sum(axis=0)).ravel())
    scaled = A.multiply(1 / norms).tocsr()
    result = {}
    for name, values in (
        ("existing_cell_force", force.reshape(3, -1)[:, rep].T),
        ("paired_face_candidate", face),
    ):
        target = np.r_[(-values * weights[:, None]).ravel(), 0.0]
        solved = lsmr(scaled, target, atol=1e-13, btol=1e-13, maxiter=20 * groups)
        if solved[1] not in (1, 2, 4, 5):
            raise ArithmeticError("pressure projection unconverged")
        p = solved[0] / norms
        residual = (G @ p).reshape(-1, 3) + values
        pressure = p[classes]
        inside = radius <= n / 8
        outside = (radius >= n / 4 + 2 * cfg.xi) & (radius <= n * 0.55)
        jump = float(pressure[inside].mean() - pressure[outside].mean())
        result[name] = dict(
            relative_density_weighted_force_residual=float(
                np.linalg.norm(residual * weights[:, None]) / np.linalg.norm(target)
            ),
            projected_jump_over_laplace=jump / (2 * cfg.sigma / (n / 4)),
            max_residual_acceleration=float(np.linalg.norm(residual, axis=1).max()),
            lsmr_stop=int(solved[1]),
            iterations=int(solved[2]),
        )
    return dict(
        n=n,
        pressure_degrees=groups,
        full_cells=n**3,
        manufactured_constant_mu_error=check,
        **result,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    dst = cli.parse_args().output
    write_status(dst, {"status": "running"})
    try:
        data = dict(
            status="completed",
            execution="classical frozen-field projection and independent floating-point time evolution",
            projection=[spherical(n) for n in (16, 32, 64)],
            paired_droplet=[droplet(n, 6 * n, paired_capillary=True) for n in (16, 32)],
        )
    except BaseException as err:
        write_status(dst, {"status": "failed", "error": repr(err)})
        raise
    write_status(dst, data)
