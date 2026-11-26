"""Sharp two-layer Poiseuille channel with exact continuum velocity and interface traction."""
import argparse
import csv
from pathlib import Path

import numpy as np

from milestone30.channel import Channel
from milestone36.run import config


def continuum(z, length, rho, mu, g):
    interface = length / 2
    # tau(z) = C - integral_0^z rho*g. Both no-slip walls fix C.
    C = (g*interface**2*(rho[0]/(2*mu[0]) + (rho[0]+rho[1]/2)/mu[1])
         / (interface/mu[0]+interface/mu[1]))
    tau_i = C - g*rho[0]*interface
    u_i = (C*interface - .5*g*rho[0]*interface**2)/mu[0]
    s = z-interface
    u = np.where(s < 0, (C*z - .5*g*rho[0]*z*z)/mu[0],
                 u_i + (tau_i*s - .5*g*rho[1]*s*s)/mu[1])
    return u, tau_i, C


def one_sided_tractions(u, mu):
    mid = len(u)//2
    # Derivative of the quadratic interpolant through the closest three cell centres.
    # Grid spacing is one lattice unit; the coordinate origin is the material interface.
    s = np.arange(3, dtype=float)+.5
    liquid_slope = np.polynomial.polynomial.polyfit(-s, u[mid-3:mid][::-1], 2)[1]
    gas_slope = np.polynomial.polynomial.polyfit(s, u[mid:mid+3], 2)[1]
    return mu[0]*liquid_slope, mu[1]*gas_slope


def study(output):
    c, _ = config()
    rows = []
    for n in (16, 32, 64, 96):
        for variant in ('legacy', 'face_harmonic', 'face_arithmetic'):
            model = Channel(n, width=0, g=1e-10, nu=c['nu_liquid'], variant=variant)
            z = np.arange(n)+.5
            rho = model.rho.ravel()[[0, -1]]
            mu = model.mu.ravel()[[0, -1]]
            ref, tau_i, wall_scale = continuum(z, n, rho, mu, model.g)
            check = one_sided_tractions(ref, mu)
            if not np.allclose(check, tau_i, rtol=1e-10, atol=0):
                raise ArithmeticError('analytic traction reconstruction failed')
            _, u, residual, radius = model.steady_linear()
            liquid, gas = one_sided_tractions(u, mu)
            rows.append(dict(n=n, closure=variant, exact_interface_stress=tau_i, liquid_stress=liquid,
                             gas_stress=gas, jump_over_interface=abs(liquid-gas)/abs(tau_i),
                             jump_over_lower_wall=abs(liquid-gas)/abs(wall_scale),
                             liquid_stress_relative_error=abs(liquid/tau_i-1),
                             gas_stress_relative_error=abs(gas/tau_i-1), linear_residual=residual,
                             spectral_radius=radius, velocity_relative_l2=np.linalg.norm(u-ref)/np.linalg.norm(ref)))
    output.mkdir(parents=True, exist_ok=True)
    with (output/'interfacial_stress.csv').open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    print(*[r for r in rows if r['n']==32], sep='\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    study(parser.parse_args().output)
