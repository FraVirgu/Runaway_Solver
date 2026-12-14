#!/usr/bin/env python3
#
# Settings for the convergence scans of V. Svensson's thesis (Sec. 4.3.1),
# for the DREAM side alone: ONE coupling step N of his JOREK-DREAM run
# (DATASET/Victor_Snapshots) is repeated with another radial, momentum or
# time resolution. Geometry, E, T_cold, n_i, grid layout, upwind scheme and
# initial f are his. run_convergence_victor.sh runs the scans.
#
# The settings are those of kinetic_from_victor.py (kinetic-only, no
# avalanche, RADIAL_BJ), and in addition:
#
#   nr, np_hot, np_re, nt     the resolution. The points below psep in the hot
#                             grid scale with np_hot (his 70 of 150). The
#                             pitch grids keep his parameters.
#   background                T_cold, n_cold, n_i, E start from the prescribed
#                             (JOREK, 100 radii) profiles instead of the
#                             previous DREAM output (6 radii).
#                             n_cold = sum Z0 n_i - n_re (quasi-neutrality).
#   f_hot/init, f_re/init     his initial f, given on the target p grid:
#                             in p, cell averages of its linear interpolant,
#                             rescaled so that int p^2 f dp is his at every
#                             (r, xi): all runs of the momentum scan start
#                             with the same densities. In r, constant beyond
#                             his first and last radii (DREAM would
#                             extrapolate linearly, below zero at the edge).
#
# Usage:
#
#   $ ./kinetic_victor_convergence.py N NR NP_HOT NP_RE NT OUTFILE
#   $ ./kinetic_victor_convergence.py 500 6 150 120 62 settings.h5   # his resolution
#
# TMAX [s] (environment): length of the run, with the background held fixed;
# default his coupling step, 6.12e-6 s.
#
# ###################################################################

import os
import sys

import h5py
import numpy as np

from kinetic_from_victor import (files_of, settings_datasets, value, write, N_COLD_PRESCRIBED,
                                 AVALANCHE_NEGLECT, LINEAR_SOLVER_RADIAL_BJ, INTERP_LINEAR)

NSUB = 200      # sub-points per cell for the averages in p


def hot_faces(n, nsep, psep, pmax):
    return np.concatenate((np.linspace(0, psep, nsep + 1), np.linspace(psep, pmax, n - nsep + 1)[1:]))


def on_p_grid(f, p, pf_old, pf_new):
    """Cell averages (weight p^2) of f(..., p) on the cells pf_new, same int p^2 f dp."""
    # Sub-points of every new cell, midpoint rule
    s = (np.arange(NSUB) + 0.5) / NSUB
    x = pf_new[:-1, None] + np.diff(pf_new)[:, None] * s
    out = np.empty(f.shape[:-1] + (pf_new.size - 1,))
    for idx in np.ndindex(f.shape[:-1]):
        y = np.interp(x, p, f[idx])
        out[idx] = np.sum(y * x**2, axis=1) / np.sum(x**2, axis=1)

    def density(g, pf):
        # DREAM's weight: p^2 at the cell centre
        return np.sum(g * (0.5 * (pf[1:] + pf[:-1]))**2 * np.diff(pf), axis=-1)
    old, new = density(f, pf_old), density(out, pf_new)
    return out * np.where(new > 0, old / np.where(new > 0, new, 1), 1)[..., None]


def pad_r(r, f, a):
    """Constant continuation to the axis and to the edge."""
    return np.concatenate(([0.0], r, [a])), np.concatenate((f[:1], f, f[-1:]))


def make_settings(n, nr, np_hot, np_re, nt, fname, tmax=None):
    out, prev, eq = files_of(n)
    for path in (out, prev, eq):
        if not os.path.exists(path):
            sys.exit(f'{path}: not found')

    with h5py.File(out, 'r') as src:
        s = {k: value(d) for k, d in settings_datasets(src['settings']).items()}
        r_ref, n_re = src['grid/r'][:], src['eqsys/n_re'][0]
        pf_hot, pf_re = src['grid/hottail/p1_f'][:], src['grid/runaway/p1_f'][:]

    nsep = int(round(np_hot * s['hottailgrid/npsep'][0] / s['hottailgrid/np'][0]))
    new_hot = hot_faces(np_hot, nsep, s['hottailgrid/psep'][0], pf_hot[-1])
    new_re = np.linspace(pf_re[0], pf_re[-1], np_re + 1)
    a = s['radialgrid/a'][0]

    changes = {
        'init/fromfile':                 os.path.abspath(prev),
        'init/eqsysignore':              'n_re;f_hot;f_re;T_cold;n_cold;n_i;E_field;W_cold;n_tot',
        'radialgrid/filename':           os.path.abspath(eq),
        'radialgrid/nr':                 nr,
        'hottailgrid/np':                np_hot,
        'hottailgrid/npsep':             nsep,
        'runawaygrid/np':                np_re,
        'timestep/nt':                   nt,
        'timestep/nsavesteps':           1,       # t = 0 and the last step
        'output/filename':               'output.h5',
        'output/timingstdout':           1,
        'eqsys/n_re/avalanche':          AVALANCHE_NEGLECT,
        'solver/linsolv':                LINEAR_SOLVER_RADIAL_BJ,
        'solver/preconditioner/enabled': 0,
    }
    if tmax:
        changes['timestep/tmax'] = float(tmax)

    # Free electrons of the prescribed ions (consecutive blocks of Z+1 charge states)
    r_i = s['eqsys/n_i/prescribed/r']
    Z0 = np.concatenate([np.arange(Z + 1) for Z in s['eqsys/n_i/Z']])
    n_cold = Z0 @ s['eqsys/n_i/prescribed/x'][:, 0, :] - np.interp(r_i, r_ref, n_re)
    changes.update({
        'eqsys/n_cold/type':         N_COLD_PRESCRIBED,
        'eqsys/n_cold/data/x':       n_cold[None, :],
        'eqsys/n_cold/data/t':       np.array([0.0]),
        'eqsys/n_cold/data/r':       r_i,
        'eqsys/n_cold/data/rinterp': INTERP_LINEAR,
        'eqsys/n_cold/data/tinterp': INTERP_LINEAR,
    })

    for q, pf_old, pf_new in (('f_hot', pf_hot, new_hot), ('f_re', pf_re, new_re)):
        g = f'eqsys/{q}/init/'
        f = np.maximum(s[g + 'x'], 0)
        if pf_new.size != pf_old.size:
            f = on_p_grid(f, s[g + 'p'], pf_old, pf_new)
        r, f = pad_r(s[g + 'r'], f, a)
        changes.update({g + 'x': f, g + 'r': r, g + 'p': 0.5 * (pf_new[1:] + pf_new[:-1])})

    s.update(changes)
    with h5py.File(fname, 'w') as dst:
        for k, x in s.items():
            write(dst, k, x)

    T = s['timestep/tmax'] if tmax else s['timestep/tmax'][0]
    print(f'{fname}: step {n}, Nr = {nr}, Np = {np_hot} ({nsep} below psep) / {np_re}, '
          f'{nt} steps of {T/nt:.3e} s')


if __name__ == '__main__':
    if len(sys.argv) != 7:
        sys.exit(f'Usage: {sys.argv[0]} N NR NP_HOT NP_RE NT OUTFILE')
    make_settings(*[int(x) for x in sys.argv[1:6]], sys.argv[6], os.environ.get('TMAX'))
