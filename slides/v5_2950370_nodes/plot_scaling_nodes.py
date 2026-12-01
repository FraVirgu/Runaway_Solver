#!/usr/bin/env python3
"""
MIRadialBJ on several nodes, Nr = 44, L2, 44 MPI ranks per node, 1 thread,
5 cores reserved per rank (run_strong_scaling_radius_nodes_snapshots.sh):
Pitagora jobs 2950370 (1 node), 2950371 (2), 2950373 (4). Job 2950372
(3 nodes) hung in its first run, before MIRadialBJ, and hit the time limit:
no data.

Per (snapshot, nodes): the repeat with the smallest setup + solve; median
over the 9 snapshots (band = min-max). Speed-up: T(1 node) / T(N nodes) per
snapshot, then median.

    python3 plot_scaling_nodes.py    -> scaling_nodes_nr44_L2.png, table on stdout
"""
import csv
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, 'scaling_nodes_nr44_L2.csv')
RES_MAX = 1e-4

runs = defaultdict(list)
for r in csv.DictReader(open(CSV)):
    assert 'FGMRES' in r['method'] and r['status'] == 'converged' and float(r['res']) <= RES_MAX, r
    runs[(r['system'], int(r['nodes']))].append((float(r['setup_s']), float(r['solve_s'])))
N = np.array(sorted({k[1] for k in runs}))
SNAPS = sorted({k[0] for k in runs})
best = np.array([[min(runs[(s, n)], key=sum) for n in N] for s in SNAPS])   # (snapshot, nodes, 2)
setup, solve = best[..., 0], best[..., 1]
total = setup + solve


def speedup(t):
    return t[:, :1] / t


print('nodes             ', ''.join(f'{n:8d}' for n in N))
for name, v in (('median total [s]', np.median(total, 0)), ('min', total.min(0)), ('max', total.max(0)),
                ('median setup', np.median(setup, 0)), ('median solve', np.median(solve, 0)),
                ('speed-up total', np.median(speedup(total), 0)), ('  min', speedup(total).min(0)),
                ('  max', speedup(total).max(0)), ('efficiency', np.median(speedup(total), 0) / N),
                ('speed-up setup', np.median(speedup(setup), 0)),
                ('speed-up solve', np.median(speedup(solve), 0))):
    print(f'{name:18s}', ''.join(f'{x:8.3f}' for x in v))

INK, MUTED, GRID, C = '#2b2b29', '#8a8a85', '#e4e3df', '#eda100'   # MIRadialBJ colour as in the other plots
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'text.color': INK, 'axes.labelcolor': INK})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.0))
main = dict(color=C, marker='D', ls='--', lw=2, ms=8, mec='white', mew=1)
up = dict(color=MUTED, marker='^', ls='-', lw=1.5, ms=6)
down = dict(color=MUTED, marker='v', ls='--', lw=1.5, ms=6)

ax1.fill_between(N, total.min(0), total.max(0), color=C, alpha=0.12, lw=0)
ax1.plot(N, np.median(total, 0), label='MIRadialBJ, total', **main)
ax1.plot(N, np.median(setup, 0), label='setup', **up)
ax1.plot(N, np.median(solve, 0), label='solve', **down)
for n, t in zip(N, np.median(total, 0)):
    ax1.annotate(f'{t:.3f} s', (n, t), xytext=(5, 9), textcoords='offset points', fontsize=9)
ax1.set_ylim(0, 0.42)
ax1.set_ylabel('time [s]')
ax1.set_title('Time (median of the 9 snapshots, band = min-max)', fontsize=10)

sp = np.median(speedup(total), 0)
ax2.plot(N, sp, label='MIRadialBJ, total', **main)
ax2.plot(N, np.median(speedup(setup), 0), label='setup', **up)
ax2.plot(N, np.median(speedup(solve), 0), label='solve', **down)
ax2.plot([1, 4], [1, 4], color=MUTED, lw=1, ls=':', label='ideal')
ax2.annotate(f'{sp[-1]:.1f}×', (N[-1], sp[-1]), xytext=(8, -3), textcoords='offset points', fontsize=9)
ax2.set_ylim(0.8, 4.2)
ax2.set_yticks([1, 2, 3, 4])
ax2.set_ylabel('speed-up  T(1 node) / T(N nodes)')
ax2.set_title('Speed-up over 1 node, 44 ranks (median)', fontsize=10)

for ax, y in ((ax1, 0.012), (ax2, 0.86)):
    ax.set_xlim(0.8, 4.4)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels([f'{n}\n({44 * n})' for n in (1, 2, 3, 4)])
    ax.set_xlabel('nodes (MPI ranks, 44 per node)')
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.text(3, y, 'no data (job hung)', ha='center', va='bottom', fontsize=8, color='#6b6b66')
ax1.legend(fontsize=8, frameon=False, loc='upper right')
ax2.legend(fontsize=8, frameon=False, loc='upper left')
fig.tight_layout()
out = os.path.splitext(CSV)[0] + '.png'
fig.savefig(out, dpi=200)
print('wrote', out)
