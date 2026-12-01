#!/usr/bin/env python3
"""
Memory breakdown, time breakdown and speed-up of the full dreami run on ONE
snapshot (default CQ_t10ms_nr44): toroidal geometry, L1, Nr = 44, Pitagora
job 2900942. Parsing, groups and colours are those of summarize_memory.py
(plot_breakdown); the data are in OUT_DATA/memory_toroidal_L1_2900942.

    python3 plot_memory_single.py [snapshot]   -> <snapshot>.png, tables on stdout
"""
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
import summarize_memory as sm

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, NullLocator

SNAP = sys.argv[1] if len(sys.argv) > 1 else 'CQ_t10ms_nr44'
byn = {n: e for n, e in sm.collect(os.path.join(ROOT, 'OUT_DATA', 'memory_toroidal_L1_2900942'))
       [SNAP]['dreami'].items() if e['stages']}
ns = sorted(byn)

# memory [GB] per stage group and time [s] per phase, as in plot_breakdown()
mem, tim, best = {}, {}, {}
for n in ns:
    v = [0.0] * len(sm.MEM_GROUPS)
    for r in byn[n]['stages']:
        k = next(i for i, (_, match) in enumerate(sm.MEM_GROUPS) if match(r['stage']))
        v[k] += max(r['added'], 0.0) / 1024
    mem[n] = v
    best[n], nrep = sm.best_timing(byn[n])
    tim[n] = [max(f(best[n]), 0.0) for _, f in sm.TIME_GROUPS]

for title, groups, val in (('memory, largest rank [GB]', sm.MEM_GROUPS, mem), ('time [s]', sm.TIME_GROUPS, tim)):
    print(f'\n{title:34s}' + ''.join(f'{n:9d}' for n in ns))
    for k, (label, _) in enumerate(groups):
        print(f'  {label:32s}' + ''.join(f'{val[n][k]:9.3f}' for n in ns))
    print(f"  {'total':32s}" + ''.join(f'{sum(val[n]):9.3f}' for n in ns))
print(f"  {'measured peak RSS [GB]':32s}" + ''.join(f"{byn[n]['stages'][-1]['peak_max'] / 1024:9.3f}" for n in ns))
print(f"  {'repeats':32s}" + ''.join(f"{len(byn[n]['timings']):9d}" for n in ns))
print('speed-up')
SPEED = [('linear solves (incl. PC setup)', 'invert', '#eda100', 'D', '--'),
         ('time loop',                      'loop',   '#6250d6', 's', '-'),
         ('whole run (wall)',               'wall',   '#2a78d6', 'o', '-')]
sp = {}
for label, key, *_ in SPEED:
    sp[key] = [best[ns[0]][key] / best[n][key] for n in ns]
    print(f'  {label:32s}' + ''.join(f'{x:9.2f}' for x in sp[key]))
    print(f"  {'   time [s]':32s}" + ''.join(f'{best[n][key]:9.2f}' for n in ns))

plt.rcParams.update({'font.size': 10, 'axes.edgecolor': sm.INK2, 'axes.labelcolor': sm.INK,
                     'xtick.color': sm.INK2, 'ytick.color': sm.INK2, 'text.color': sm.INK,
                     'axes.spines.top': False, 'axes.spines.right': False})
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(14, 5.0))


def bars(ax, groups, values, ylabel, title):
    x = range(len(ns))
    bottom = [0.0] * len(ns)
    for k, (label, _) in enumerate(groups):
        h = [values[n][k] for n in ns]
        ax.bar(x, h, bottom=bottom, width=0.62, color=sm.SERIES[k], label=label, edgecolor='white', linewidth=1)
        bottom = [b + v for b, v in zip(bottom, h)]
    for i, tot in enumerate(bottom):
        ax.text(i, tot, f'{tot:.3g}', ha='center', va='bottom', fontsize=9, color=sm.INK2)
    ax.set_xticks(list(x), [str(n) for n in ns])
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.grid(True, axis='y', color=sm.GRID, lw=0.8)


bars(a1, sm.MEM_GROUPS, mem, 'memory per rank, largest rank [GB]', 'Memory breakdown')
bars(a2, sm.TIME_GROUPS, tim, 'time [s]', 'Time breakdown')
for label, key, c, mk, ls in SPEED:
    a3.plot(ns, sp[key], color=c, marker=mk, ls=ls, lw=2, ms=8, mec='white', mew=1, label=label)
a3.plot(ns, ns, color='#8a8a85', lw=1, ls=':', label='ideal')
a3.set_xscale('log', base=2)
a3.set_yscale('log', base=2)
a3.set_xticks(ns, [str(n) for n in ns])
a3.xaxis.set_minor_locator(NullLocator())
a3.set_yticks([1, 2, 4, 8, 16, 32, 64], ['1', '2', '4', '8', '16', '32', '64'])
a3.yaxis.set_minor_formatter(NullFormatter())
a3.set_ylim(0.8, 64)
a3.set_ylabel('speed-up  T(1) / T(n)')
a3.set_title('Speed-up over 1 rank', fontsize=11)
a3.grid(True, color=sm.GRID, lw=0.8)
for ax in (a1, a2, a3):
    ax.set_xlabel('MPI ranks')
    ax.set_axisbelow(True)
    h, l = ax.get_legend_handles_labels()
    if ax is not a3:
        h, l = h[::-1], l[::-1]    # same order as the stack
    ax.legend(h, l, fontsize=9, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.15),
              ncol=2 if ax is a1 else 1, columnspacing=1.0, handlelength=1.8)
fig.tight_layout()
out = os.path.join(HERE, SNAP + '.png')
fig.savefig(out, dpi=200, bbox_inches='tight', pad_inches=0.05)
print('wrote', out)
