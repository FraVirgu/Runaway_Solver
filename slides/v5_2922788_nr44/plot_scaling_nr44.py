#!/usr/bin/env python3
"""
Radius-parallel strong scaling, Nr = 44, L2 (Pitagora job 2922788,
run_scaling_nr1_cluster.sh with NR=44): whole radii per rank, n = 1 ... 44.

Per (snapshot, solver, n): the repeat with the smallest setup + solve.
A run counts if it is "converged" with true relative residual <= RES_MAX.
Only the Euclid(1) smoother is plotted: with the default one every run fails
(the counts are printed).
  left    time to solution, median over the snapshots, band = min-max
  right   speed-up T(1) / T(n) per snapshot, median over the snapshots;
          for MIRadialBJ also of the setup and of the solve alone

    python3 plot_scaling_nr44.py    -> scaling_nr44_L2.png, tables on stdout
"""
import csv
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, NullLocator

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, 'scaling_nr44_L2.csv')
RES_MAX = 1e-4

runs = defaultdict(list)
for r in csv.DictReader(open(CSV)):
    kind = 'V-cyc' if 'V-cyc' in r['method'] else 'FGMRES'
    runs[(kind, r['smoother'], r['system'], int(r['nprocs']))].append(r)
N = sorted({k[3] for k in runs})
SNAPS = sorted({k[2] for k in runs})


def ok(r):
    return r['status'] == 'converged' and float(r['res']) <= RES_MAX


print('successful runs')
for kind in ('V-cyc', 'FGMRES'):
    for sm in ('default', 'euclid'):
        rs = [r for k, v in runs.items() if k[:2] == (kind, sm) for r in v]
        print(f'  {kind:7s} {sm:8s} {sum(map(ok, rs))} / {len(rs)}')


def times(kind):
    """setup, solve [s] and its, arrays (snapshot, n), Euclid smoother."""
    setup, solve, its = (np.full((len(SNAPS), len(N)), np.nan) for _ in range(3))
    for i, s in enumerate(SNAPS):
        for j, n in enumerate(N):
            good = [r for r in runs[(kind, 'euclid', s, n)] if ok(r)]
            if good:
                b = min(good, key=lambda r: float(r['setup_s']) + float(r['solve_s']))
                setup[i, j], solve[i, j], its[i, j] = float(b['setup_s']), float(b['solve_s']), int(b['its'])
    assert not np.isnan(setup).any(), 'a Euclid run is missing or failed'
    return setup, solve, its


def speedup(t):
    return np.median(t[:, :1] / t, axis=0)


SOLVERS = [  # same colours and markers as in plot_scaling_nr1.py
    ('FGMRES', '[GMRES+AMG/Euclid(1)] + FGMRES (MIRadialBJ)', '#eda100', 'D', '--'),
    ('V-cyc',  'AMG/Euclid(1) + GMRES',                      '#eb6834', 's', '-'),
]

INK, MUTED, GRID = '#2b2b29', '#8a8a85', '#e4e3df'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'text.color': INK, 'axes.labelcolor': INK})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.0))
N = np.array(N)

for kind, label, c, mk, ls in SOLVERS:
    setup, solve, its = times(kind)
    tot = setup + solve
    med, lo, hi = np.median(tot, axis=0), tot.min(axis=0), tot.max(axis=0)
    sp = speedup(tot)
    sty = dict(color=c, marker=mk, ls=ls, lw=2, ms=8, mec='white', mew=1)
    ax1.fill_between(N, lo, hi, color=c, alpha=0.12, lw=0)
    ax1.plot(N, med, label=label, **sty)
    ax2.plot(N, sp, label=('MIRadialBJ' if kind == 'FGMRES' else label) + ', total', **sty)
    print(f'\n{label}')
    print('  n                 ', ''.join(f'{n:9d}' for n in N))
    for name, v in (('median total [s]', med), ('min', lo), ('max', hi),
                    ('median setup', np.median(setup, axis=0)), ('median solve', np.median(solve, axis=0)),
                    ('speed-up total', sp), ('  min', (tot[:, :1] / tot).min(axis=0)),
                    ('  max', (tot[:, :1] / tot).max(axis=0)),
                    ('efficiency', sp / N),
                    ('speed-up setup', speedup(setup)), ('speed-up solve', speedup(solve))):
        print(f'  {name:18s}', ''.join(f'{x:9.2f}' for x in v))
    print(f"  {'its min-max':18s}", ''.join(f'{int(a):>5d}-{int(b):<3d}' for a, b in zip(its.min(0), its.max(0))))
    if kind == 'FGMRES':
        ax2.plot(N, speedup(setup), color=MUTED, marker='^', ls='-', lw=1.5, ms=6, label='MIRadialBJ, setup only')
        ax2.plot(N, speedup(solve), color=MUTED, marker='v', ls='--', lw=1.5, ms=6, label='MIRadialBJ, solve only')
    ax1.annotate(f'{med[-1]:.2f} s', (N[-1], med[-1]), xytext=(7, -3), textcoords='offset points', fontsize=9)
    if kind == 'FGMRES':
        ax2.annotate(f'{sp[-1]:.0f}×', (N[-1], sp[-1]), xytext=(7, -3), textcoords='offset points', fontsize=9)

ax2.plot(N, N, color=MUTED, lw=1, ls=':', label='ideal')

for ax in (ax1, ax2):
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.set_xticks(N)
    ax.set_xticklabels([str(n) for n in N])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(0.9, 64)
    ax.set_xlabel('MPI ranks (44/n whole radii per rank)')
    ax.grid(True, which='major', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.yaxis.set_minor_formatter(NullFormatter())
t1 = [0.5, 1, 2, 5, 10, 20, 50]
ax1.set_yticks(t1)
ax1.set_yticklabels([f'{t:g}' for t in t1])
ax1.set_ylabel('time to solution, setup + solve [s]')
ax1.set_title('Time (median of the 9 snapshots, band = min-max)', fontsize=10)
ax1.set_ylim(0.3, 110)
ax1.legend(fontsize=8, frameon=False, loc='upper right')
ax2.set_yticks(N)
ax2.set_yticklabels([str(n) for n in N])
ax2.set_ylabel('speed-up  T(1) / T(n)')
ax2.set_title('Speed-up over the same solver on 1 rank (median)', fontsize=10)
ax2.legend(fontsize=8, frameon=False, loc='upper left')
fig.tight_layout()
out = os.path.splitext(CSV)[0] + '.png'
fig.savefig(out, dpi=200)
print('\nwrote', out)
