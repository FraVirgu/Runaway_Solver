#!/usr/bin/env python3
"""
Convergence of the runs of run_convergence_victor.sh: each scan against its
finest run, as in V. Svensson's thesis (Sec. 4.3.1).

OUTDIR/<N>/<scan>_nr<Nr>_np<Nphot>-<Npre>_nt<Nt>/output.h5, with scan =
radial, momentum or time. Quantities, computed from f at the first and last
times (in kinetic-only mode the stored j_re and n_re are frozen):

    I_RE    runaway current [A], DREAM's definition: the same integral gives
            the I_p stored in his outputs from their j_tot
    N_re    number of runaways (per radian-free V', sum n_re V' dr)
    j_re    profile of the f_re current density, j/(B/Bmin)
    n_tail  profile of the f_hot density above p = 0.1

Two tables per scan: the state at the last time, and the change over the run.
One coupling step changes f by < 1 %, so the state mostly shows how well the
initial data are represented; the change shows the solver.

Profiles are interpolated linearly in r onto the reference grid; the error is
||x - x_ref|| / ||x_ref||. 'order' is log(e_k/e_k+1) / log(h_k/h_k+1) between
consecutive runs; it is overestimated when k+1 is close to the reference.

Usage:

    python3 convergence_victor.py OUTDIR [--plot FILE.png]
    python3 convergence_victor.py OUTDIR/convergence.json --plot FILE.png
        (the first form writes the json: enough to plot on another machine)
"""

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

EC = 1.602176634e-19 * 299792458.0
P_TAIL = 0.1
QUANTITIES = ['I_RE', 'N_re', 'j_re', 'n_tail']
SCANS = {'radial': 'Nr', 'momentum': 'Np_hot', 'time': 'Nt'}
COLORS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']


def moments(path):
    import h5py
    with h5py.File(path, 'r') as h:
        g, geo = h['grid'], h['grid/geometry']
        VpVol, dr = g['VpVol'][:], g['dr'][:]
        to_I = (VpVol * dr * np.ravel(geo['GR0']) * np.ravel(geo['FSA_R02OverR2'])
                / (2 * np.pi * np.ravel(geo['Bmin'])))
        re_, hot = g['runaway'], g['hottail']
        p, xi, dp, dxi = (re_[k][:] for k in ('p1', 'p2', 'dp1', 'dp2'))
        w_re = re_['Vprime'][:] * dxi[:, None] * dp / VpVol[:, None, None]
        tail = hot['p1'][:] > P_TAIL
        w_hot = (hot['Vprime'][:] * hot['dp2'][:][:, None] * hot['dp1'][:] / VpVol[:, None, None])[:, :, tail]
        res = []
        for k in (0, -1):
            f = h['eqsys/f_re'][k]
            j = EC * 2 * np.pi * np.einsum('ijk,j,k->i', f, xi * dxi, p**3 / np.sqrt(1 + p**2) * dp)
            res.append({'I_RE': np.sum(j * to_I), 'N_re': np.sum(f * w_re, axis=(1, 2)) @ (VpVol * dr),
                        'j_re': j, 'n_tail': np.sum(h['eqsys/f_hot'][k][:, :, tail] * w_hot, axis=(1, 2)),
                        'min_f_re': f.min() / f.max()})
        out = {'r': g['r'][:].tolist(), 'negative': float(res[1]['min_f_re'])}
    for q in QUANTITIES:
        out[q] = {'state': np.asarray(res[1][q]).tolist(),
                  'change': np.asarray(res[1][q] - res[0][q]).tolist()}
    return out


def collect(outdir):
    data = {}
    for d in sorted(glob.glob(os.path.join(outdir, '*', '*_nr*_np*_nt*'))):
        m = re.fullmatch(r'(\w+?)_nr(\d+)_np(\d+)-(\d+)_nt(\d+)', os.path.basename(d))
        path = os.path.join(d, 'output.h5')
        if not m or not os.path.exists(path):
            continue
        nr, nph, npr, nt = map(int, m.groups()[1:])
        try:
            run = moments(path)
        except (OSError, KeyError) as e:
            print(f'{path}: unreadable ({e})')
            continue
        run.update(nr=nr, np_hot=nph, np_re=npr, nt=nt)
        data.setdefault(os.path.basename(os.path.dirname(d)), {}).setdefault(m.group(1), []).append(run)
    return data


def resolution(run, scan):
    return run[{'radial': 'nr', 'momentum': 'np_hot', 'time': 'nt'}[scan]]


def errors(runs, kind):
    ref, errs = runs[-1], {q: [] for q in QUANTITIES}
    for run in runs[:-1]:
        for q in QUANTITIES:
            x, y = np.asarray(run[q][kind]), np.asarray(ref[q][kind])
            if x.ndim:
                x = np.interp(ref['r'], run['r'], x)
            errs[q].append(float(np.linalg.norm(x - y) / np.linalg.norm(y)))
    return errs


def table(step, scan, runs, kind):
    ref, errs = runs[-1], errors(runs, kind)
    label = {'radial': 'Nr', 'momentum': 'Np hot/re', 'time': 'Nt'}[scan]
    name = (lambda r: f"{r['np_hot']}/{r['np_re']}") if scan == 'momentum' else (lambda r: str(resolution(r, scan)))
    print(f"\n=== step {step}, {scan} scan, {'state at the last time' if kind == 'state' else 'change over the run'}"
          f" (reference {label} = {name(ref)}, I_RE {'' if kind == 'state' else 'change '}= {ref['I_RE'][kind]:.5e} A)")
    print(f'  {label:>10} {"I_RE [A]":>13}' + ''.join(f'{"err " + q:>12}' for q in QUANTITIES) + '   order')
    for i, run in enumerate(runs[:-1]):
        order = ''
        if i > 0:
            h = np.log(resolution(run, scan) / resolution(runs[i-1], scan))
            order = ' '.join(f'{np.log(errs[q][i-1] / errs[q][i]) / h:5.2f}' if errs[q][i] > 0 and errs[q][i-1] > 0
                             else '    -' for q in QUANTITIES)
        print(f"  {name(run):>10} {run['I_RE'][kind]:13.5e}" + ''.join(f'{errs[q][i]:12.3e}' for q in QUANTITIES)
              + '   ' + order)


def plot(data, fname):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [(s, k) for s in data for k in ('state', 'change')]
    fig, axes = plt.subplots(len(rows), 3, figsize=(11, 3.3 * len(rows)), squeeze=False)
    for i, (step, kind) in enumerate(rows):
        for ax, scan in zip(axes[i], SCANS):
            runs = data[step].get(scan, [])
            if len(runs) < 2:
                ax.set_visible(False)
                continue
            x = [resolution(r, scan) for r in runs[:-1]]
            for q, e, c in zip(QUANTITIES, errors(runs, kind).values(), COLORS):
                ax.loglog(x, e, 'o-', color=c, label=q)
            ax.set_xticks(x, [str(v) for v in x])
            ax.minorticks_off()
            ax.set_xlabel(f'{SCANS[scan]}  (reference {resolution(runs[-1], scan)})')
            ax.set_title(f'step {step}, {scan}: {kind}', fontsize=10)
            ax.grid(alpha=0.3)
        axes[i][0].set_ylabel('relative error vs finest')
    axes[0][0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(fname, dpi=200)
    print(f'\nPlot saved as {fname}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('path', help='OUTDIR of run_convergence_victor.sh, or its convergence.json')
    ap.add_argument('--plot', metavar='FILE')
    args = ap.parse_args()

    if os.path.isdir(args.path):
        data = collect(args.path)
        with open(os.path.join(args.path, 'convergence.json'), 'w') as f:
            json.dump(data, f)
    else:
        with open(args.path) as f:
            data = json.load(f)
    if not data:
        sys.exit(f'No finished runs in {args.path}')
    for step in data:
        for scan in SCANS:
            runs = data[step].get(scan, [])
            runs.sort(key=lambda r: resolution(r, scan))
            if len(runs) < 2:
                print(f'\n=== step {step}, {scan} scan: {len(runs)} run(s), nothing to compare')
                continue
            for kind in ('state', 'change'):
                table(step, scan, runs, kind)
            print(f"  most negative f_re / max f_re over the scan: {min(r['negative'] for r in runs):.1e}")
    if args.plot:
        try:
            plot(data, args.plot)
        except ImportError:
            print('\nmatplotlib not available: copy convergence.json and plot it elsewhere')


if __name__ == '__main__':
    main()
