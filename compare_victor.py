#!/usr/bin/env python3
"""
Compare the kinetic-only runs DATASET/Victor_Snapshots/runs/<N>/output.h5
(examples/kinetic_from_victor.py) with V. Svensson's output_<N>.h5.

For every quantity (2-norms over all its cells, at the last time):

    start   ||ours(0) - ref(0)|| / ||ref(0)||        same initial state?
    error   ||ours(end) - ref(end)|| / ||ref(end)||
    change  ||ref(end) - ref(0)|| / ||ref(end)||     evolution of the reference
    err/chg error / change: the part of the evolution that is missed. The
            runs are short (6 us), so a small error alone says little: a run
            that does nothing has err/chg = 1.

Quantities: f_hot, its part at p > P_TAIL, f_re (norms weighted with the
phase-space volume), and moments computed here from f in the same way for
both runs (in kinetic-only mode the stored n_re, j_re, ... are frozen):
n_tail (f_hot at p > P_TAIL), n_re and the parallel current moment of f_re,
without the factor e and the bounce-average weights (j~ = int v xi0 f).

Usage:

    python3 compare_victor.py            # all the runs found
    python3 compare_victor.py 3000 500
"""

import glob
import os
import sys

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VICTOR_DIR = os.path.join(HERE, 'DATASET', 'Victor_Snapshots')
P_TAIL = 0.1


def load(fname):
    with h5py.File(fname, 'r') as f:
        d = {'t': f['grid/t'][:], 'n_re_stored': f['eqsys/n_re'][:]}
        VpVol = f['grid/VpVol'][:]
        for name, grid in (('f_hot', 'hottail'), ('f_re', 'runaway')):
            g = f['grid/' + grid]
            dV = g['Vprime'][:] * g['dp1'][:] * g['dp2'][:][:, None]
            d[name] = f['eqsys/' + name][:][[0, -1]]
            d[name + '_w'] = dV / VpVol[:, None, None]      # density weights
            d[name + '_p'] = g['p1'][:]
            d[name + '_xi'] = g['p2'][:]
    return d


def quantities(d):
    """{name: (values [time, ...], weights or None)} at the first and last times."""
    fh, wh, ph = d['f_hot'], d['f_hot_w'], d['f_hot_p']
    fr, wr, pr = d['f_re'], d['f_re_w'], d['f_re_p']
    tail = ph > P_TAIL
    v_xi = pr / np.sqrt(1 + pr**2) * d['f_re_xi'][:, None]
    return {
        'f_hot':         (fh, wh),
        'f_hot tail':    (fh[..., tail], wh[..., tail]),
        'f_re':          (fr, wr),
        'n_tail':        ((fh * wh)[..., tail].sum(axis=(2, 3)), None),
        'n_re = int f_re': ((fr * wr).sum(axis=(2, 3)), None),
        'j~ of f_re':    ((fr * wr * v_xi).sum(axis=(2, 3)), None),
    }


def norm(x, w):
    return np.sqrt(np.sum(x**2 * (1 if w is None else w)))


def compare(n):
    ref = load(os.path.join(VICTOR_DIR, 'output', f'output_{n:06d}.h5'))
    our = load(os.path.join(VICTOR_DIR, 'runs', f'{n:06d}', 'output.h5'))

    print(f'=== {n:06d}   {ref["t"].size - 1} steps, {ref["t"][-1]:.3e} s')
    if not np.allclose(ref['t'], our['t'], rtol=1e-10):
        print('    WARNING: the time grids differ')
    for k in ('f_hot_w', 'f_re_w', 'f_hot_p', 'f_re_p'):
        err = np.abs(ref[k] - our[k]).max() / np.abs(ref[k]).max()
        if err > 1e-10:
            print(f'    WARNING: {k} (grid) differs, max {err:.1e} relative')

    # The moments above against DREAM's own (reference, last time)
    n_re = (ref['f_re'][-1] * ref['f_re_w']).sum(axis=(1, 2))
    print(f'    check of the moments: int f_re vs stored n_re (reference): '
          f'{np.abs(n_re / ref["n_re_stored"][-1] - 1).max():.1e}')

    print(f'    {"":16s} {"start":>9s} {"error":>9s} {"change":>9s} {"err/chg":>9s}')
    qr, qo = quantities(ref), quantities(our)
    for name, (r, w) in qr.items():
        o = qo[name][0]
        end = norm(r[1], w)
        start = norm(o[0] - r[0], w) / norm(r[0], w)
        error = norm(o[1] - r[1], w) / end
        change = norm(r[1] - r[0], w) / end
        print(f'    {name:16s} {start:9.1e} {error:9.1e} {change:9.1e} {error/change:9.1e}')
    for label, q in (('n_tail', 'n_tail'), ('n_re', 'n_re = int f_re')):
        r, o = qr[q][0], qo[q][0]
        print(f'    relative growth of {label} per radius')
        print('      reference', ' '.join(f'{x:10.3e}' for x in r[1] / r[0] - 1))
        print('      ours     ', ' '.join(f'{x:10.3e}' for x in o[1] / o[0] - 1))
    print(f'    negative cells at the end (ours / reference): '
          f'f_hot {np.mean(our["f_hot"][1] < 0):.2%} / {np.mean(ref["f_hot"][1] < 0):.2%}   '
          f'f_re {np.mean(our["f_re"][1] < 0):.2%} / {np.mean(ref["f_re"][1] < 0):.2%}')
    print()


if __name__ == '__main__':
    runs = [int(a) for a in sys.argv[1:]] or sorted(
        int(os.path.basename(os.path.dirname(f)))
        for f in glob.glob(os.path.join(VICTOR_DIR, 'runs', '*', 'output.h5')))
    for n in runs:
        compare(n)
