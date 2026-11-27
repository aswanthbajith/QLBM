"""Cross-check common 2D/3D operators against the authors' running Fortran code.

The external code remains under its original license and is obtained separately.
An observation-only write in Collision_h_g records the actual source and
equilibrium immediately after computation. Original periodic boundaries and
distributions are evolved for three steps. No complete D2Q9/D3Q19 equivalence
is assumed. The numeric fixture allows replay without a Fortran toolchain.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import tempfile
import numpy as np
from milestone18.transport import C19
from milestone28.arithmetic import JointMacros
from milestone34.arithmetic import Equilibrium
from milestone35.arithmetic import Stencil
from milestone36.arithmetic import InterfacePolynomial
from milestone37.circuit import ConnectedInterface
from .dam_break import write_status
from . import gates

BLOB = "c683a1af0b82569c299fb445555ebf5253f627fc"
EXTERNAL_URL = "https://github.com/AbbasHub/Improved_Phase-Field_LBM_2D"
D2 = [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)]

OBSERVATION = """
        if ((t==0.or.t==2).and.mod(X,3)==1.and.mod(Y,3)==1.and. &
             X>1.and.X<Nx.and.Y>1.and.Y<Ny) then
            write(72,'(*(ES25.17E3,1X))') dble(t),dble(X),dble(Y),P(X,Y),Ux(X,Y),Uy(X,Y), &
                Rho(X,Y),mu(X,Y),DcDx(X,Y),DcDy(X,Y),ni(X,Y),nj(X,Y),hlp(1)/Wa(1),hlp(2)/Wa(2), &
                geq,(C(X+ex(i_diag),Y+ey(i_diag)),i_diag=0,8)
        end if
"""
DRIVER = """
program observe
use SHARE
implicit none
open(72,file='measurements.txt',status='replace',action='write')
call Initialize_distributions
do t=0,2
  call Improved_PhaseField_h_g
end do
close(72)
end program observe
"""


def make_fixture(source, fixture, compiler):
    raw = Path(source).read_bytes()
    # Normalize a text-mode checkout only if its CRLF representation matches the known Git blob.
    lf = raw.replace(b"\r\n", b"\n")
    blobs = (raw, lf, lf.replace(b"\n", b"\r\n"))
    if not any(
        hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest() == BLOB for b in blobs
    ):
        raise ValueError("source differs from pinned author code")
    text = lf.decode()
    main = text.index("PROGRAM Conservative_PhaseField_Periodic_2D")
    routines = text.index("SUBROUTINE Initialize_distributions", main)
    text = text[:main] + DRIVER + text[routines:]
    begin = text.index("SUBROUTINE Collision_h_g")
    end = text.index("SUBROUTINE Boundary_Conditions_f", begin)
    section = text[begin:end]
    anchor = "geq(:) = P(X,Y) * Wa(:) + Ga_Wa(:)\n"
    if section.count(anchor) != 1:
        raise ValueError("external observation point changed")
    section = section.replace(
        "IMPLICIT NONE", "IMPLICIT NONE\n        integer :: i_diag", 1
    )
    text = text[:begin] + section.replace(anchor, anchor + OBSERVATION) + text[end:]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "observable.f90").write_text(text)
        subprocess.run(
            [
                *shlex.split(compiler),
                "-O2",
                "-ffree-line-length-none",
                "observable.f90",
                "-o",
                "reference",
            ],
            cwd=root,
            check=True,
        )
        subprocess.run([str(root / "reference")], cwd=root, check=True)
        rows = np.loadtxt(root / "measurements.txt")
    np.savez_compressed(fixture, rows=rows, source_git_blob=BLOB)


def compare(fixture):
    with np.load(fixture, allow_pickle=False) as data:
        if str(data["source_git_blob"]) != BLOB:
            raise ValueError("fixture source identity mismatch")
        rows = data["rows"]
    if rows.ndim != 2 or rows.shape[1] != 32 or not np.all(np.isfinite(rows)):
        raise ValueError("invalid external measurements")
    expected = {
        (time, x, y)
        for time in (0, 2)
        for x in range(4, 128, 3)
        for y in range(4, 128, 3)
    }
    if len(rows) != len(expected) or {tuple(row[:3]) for row in rows} != expected:
        raise ValueError("missing, duplicate or unexpected external measurement")
    k = 48
    s = 1 << k
    project = np.array([D2.index(tuple(c[:2])) for c in C19])
    # On fields constant in z, the D3Q19 x-y stencil collapses exactly to D2Q9.
    ticks = np.rint(s * rows[:, 23:][:, project]).astype(np.int64)
    G = Stencil(k).evaluate(ticks, verify=False)
    poly = InterfacePolynomial(k, 4.0, lap_den=6)
    m = poly.evaluate(np.column_stack((ticks[:, 0], G[:, 3])), verify=False)[:, -1]
    interface = ConnectedInterface(k).evaluate(ticks, verify=False)
    phase_pop = np.zeros((len(rows), 26), np.int64)
    phase_pop[:, 19] = ticks[:, 0]
    density = JointMacros(k, 1000.0, 1.0, 0.1).evaluate(phase_pop, verify=False)[:, 5]
    # Physical chemical potential and acceleration evaluated with M38 gate kernels.
    w = k + 9
    chemical = gates.scale_by(w, k, round(0.01 / poly.den * s)).evaluate(
        m[:, None], verify=False
    )[:, 0]
    potential_over_rho = gates.divide(w, k).evaluate(
        np.column_stack((chemical, density)), verify=False
    )[:, 0]
    cap = []
    for d in (0, 1):
        gd = gates.scale_by(w, k, round(s / 12)).evaluate(G[:, d, None], verify=False)[
            :, 0
        ]
        cap.append(
            gates.product(w, k).evaluate(
                np.column_stack((potential_over_rho, gd)), verify=False
            )[:, 0]
            / s
        )
    cap = np.column_stack(cap)
    source = interface[:, [3, 5]] / s  # 4/xi = 1 for the authors' xi=4
    grad = G[:, :2] / (12 * s)
    normal = interface[:, :2] / s
    eq_inputs = np.column_stack((rows[:, 3:6], np.zeros(len(rows))))
    eq = Equilibrium(k).evaluate(
        np.rint(eq_inputs * s).astype(np.int64), verify=False
    ) / (72 * s)
    eq_xy = np.column_stack([eq[:, project == i].sum(axis=1) for i in range(9)])
    magnitude = np.linalg.norm(rows[:, 8:10], axis=1)
    resolved = magnitude >= 1e-4
    if not resolved.any() or not (rows[:, 4:6] != 0).any():
        raise AssertionError("inactive external fixture")

    def err(a, b):
        return float(np.max(np.abs(a - b)))

    errors = dict(
        density=err(density / s, rows[:, 6]),
        phase_gradient=err(grad, rows[:, 8:10]),
        chemical_potential=err(chemical / s, rows[:, 7]),
        capillary_acceleration=err(
            cap, rows[:, 7, None] * rows[:, 8:10] / rows[:, 6, None]
        ),
        normalized_interface_resolved=err(normal[resolved], rows[resolved, 10:12]),
        sharpening_vector=err(source, rows[:, 12:14]),
        hydro_equilibrium_xy=err(eq_xy, rows[:, 14:23]),
    )
    tol = dict(
        density=1e-13,
        phase_gradient=1e-13,
        chemical_potential=1e-13,
        capillary_acceleration=1e-10,
        normalized_interface_resolved=1e-10,
        sharpening_vector=1e-10,
        hydro_equilibrium_xy=1e-13,
    )
    return dict(
        numerical_pass=all(errors[k] <= tol[k] for k in tol),
        samples=len(rows),
        source_repo=EXTERNAL_URL,
        source_git_blob=BLOB,
        observed_steps=[0, 2],
        resolved_normal_samples=int(resolved.sum()),
        resolved_normal_min_gradient=1e-4,
        all_samples_normal_max_abs=err(normal, rows[:, 10:12]),
        m38_cutoff_inactive=int((interface[:, -1] == 0).sum()),
        max_abs_errors=errors,
        tolerances=tol,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source",
        type=Path,
        help="pinned author Fortran file; omission replays fixture",
    )
    p.add_argument("--compiler", default="gfortran")
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    if args.source:
        make_fixture(args.source, args.fixture, args.compiler)
    result = compare(args.fixture)
    write_status(args.report, result)
    print(json.dumps(result, indent=2))
    if not result["numerical_pass"]:
        raise SystemExit(1)
