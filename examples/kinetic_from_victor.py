#!/usr/bin/env python3
#
# Kinetic-only (-dream_kinetic_only) versions of V. Svensson's JOREK-DREAM
# runs in DATASET/Victor_Snapshots.
#
# Run N needs three files:
#   output/output_<N>.h5     its settings (and the reference solution)
#   output/output_<N-1>.h5   the previous run, which it is initialised from
#   eq_tmp/eq_tmp_<N>.h5     its (numerical) equilibrium
# Every N with all three gets a settings file runs/<N>/settings.h5. The
# settings group of output_<N>.h5 is copied as it is (grids, geometry,
# initial f_hot and f_re, E, T_cold, n_i, time step, ...), except:
#
#   init/fromfile, radialgrid/filename, output/filename
#                        local paths, relative to runs/<N>
#   eqsys/n_cold         self-consistent -> prescribed, as kinetic-only mode
#                        requires: n_cold(t, r) of output_<N>.h5
#   eqsys/n_re/avalanche kinetic -> neglect: the source depends on n_re, so
#                        kinetic-only mode drops it anyway
#   solver               LU -> RADIAL_BJ, no DREAM preconditioner
#   output/timingstdout  on
#
# (The settings are copied with h5py: the DREAM Python interface cannot load
# those of the source version.)
#
# Run as
#
#   $ ./kinetic_from_victor.py            # all runs
#   $ ./kinetic_from_victor.py 3000       # some of them
#
# then, in each DATASET/Victor_Snapshots/runs/<N> (the paths are relative),
#
#   $ PETSC_OPTIONS="-dream_kinetic_only -dream_scale diag" \
#         mpirun -n 1 $DREAM_ROOT/build/iface/dreami settings.h5
#
# and compare_victor.py for the comparison with the reference.
#
# ###################################################################

import glob
import os
import re
import sys

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VICTOR_DIR = os.path.normpath(os.path.join(HERE, '..', 'DATASET', 'Victor_Snapshots'))

# OptionConstants.enum.hpp
N_COLD_PRESCRIBED = 1
AVALANCHE_NEGLECT = 1
LINEAR_SOLVER_RADIAL_BJ = 8
INTERP_LINEAR = 1


def files_of(n):
    return (os.path.join(VICTOR_DIR, 'output', f'output_{n:06d}.h5'),
            os.path.join(VICTOR_DIR, 'output', f'output_{n-1:06d}.h5'),
            os.path.join(VICTOR_DIR, 'eq_tmp', f'eq_tmp_{n:06d}.h5'))


def available_runs():
    """All N with output_<N>, output_<N-1> and eq_tmp_<N>."""
    ns = [int(re.search(r'output_(\d+)\.h5$', f).group(1))
          for f in glob.glob(os.path.join(VICTOR_DIR, 'output', 'output_*.h5'))]
    return [n for n in sorted(ns) if all(os.path.exists(f) for f in files_of(n))]


def value(dset):
    """Value of a setting; strings (either HDF5 representation) as str."""
    x = dset[()]
    if dset.dtype.kind == 'S':
        return b''.join(np.ravel(x)).decode()
    if dset.dtype.kind == 'O':
        x = np.ravel(x)[0]
        return x.decode() if isinstance(x, bytes) else x
    return x


def write(dst, name, x):
    if name in dst:
        del dst[name]
    if isinstance(x, str):
        # same string type as the DREAM Python interface
        dst.create_dataset(name, data=[x.encode()], dtype=h5py.string_dtype('ascii'))
    else:
        dst.create_dataset(name, data=np.atleast_1d(x))


def settings_datasets(group):
    """{name: dataset} of all the non-empty datasets in a settings tree."""
    found = {}
    def visit(name, obj):
        # An empty array is the default of the setting it belongs to
        if isinstance(obj, h5py.Dataset) and obj.size > 0:
            found[name] = obj
    group.visititems(visit)
    return found


def make_settings(n):
    out, prev, eq = files_of(n)
    run_dir = os.path.join(VICTOR_DIR, 'runs', f'{n:06d}')
    os.makedirs(run_dir, exist_ok=True)
    fname = os.path.join(run_dir, 'settings.h5')
    rel = lambda path: os.path.relpath(path, run_dir)

    with h5py.File(out, 'r') as src, h5py.File(fname, 'w') as dst:
        ref = settings_datasets(src['settings'])
        for name, dset in ref.items():
            write(dst, name, value(dset))

        changes = {
            'init/fromfile':                 rel(prev),
            'radialgrid/filename':           rel(eq),
            'output/filename':               'output.h5',
            'eqsys/n_cold/type':             N_COLD_PRESCRIBED,
            'eqsys/n_cold/data/x':           src['eqsys/n_cold'][:],
            'eqsys/n_cold/data/t':           src['grid/t'][:],
            'eqsys/n_cold/data/r':           src['grid/r'][:],
            'eqsys/n_cold/data/rinterp':     INTERP_LINEAR,
            'eqsys/n_cold/data/tinterp':     INTERP_LINEAR,
            'eqsys/n_re/avalanche':          AVALANCHE_NEGLECT,
            'solver/linsolv':                LINEAR_SOLVER_RADIAL_BJ,
            'solver/preconditioner/enabled': 0,
            'output/timingstdout':           1,
        }
        for name, x in changes.items():
            write(dst, name, x)

    # Read back: only the intended settings may differ
    with h5py.File(out, 'r') as src, h5py.File(fname, 'r') as dst:
        ref, new = settings_datasets(src['settings']), settings_datasets(dst)
        differ = {k for k in ref.keys() | new.keys()
                  if k not in ref or k not in new
                  or not np.array_equal(value(ref[k]), value(new[k]))}
        unexpected = differ - changes.keys()
        if unexpected:
            sys.exit(f'{fname}: unexpected differences from {out}: {sorted(unexpected)}')

        nt, tmax = value(new['timestep/nt'])[0], value(new['timestep/tmax'])[0]
        nhot, nre = src['eqsys/f_hot'].shape[1:], src['eqsys/f_re'].shape[1:]
        print(f'{n}: wrote {os.path.relpath(fname)}')
        print(f'    {nt} steps of {tmax/nt:.3e} s   f_hot {nhot}  f_re {nre} (nr, nxi, np)'
              f'   {np.prod(nhot) + np.prod(nre)} unknowns')
        for k in sorted(differ):
            old = value(ref[k]) if k in ref else '(not set)'
            val = value(new[k])
            if not isinstance(val, str) and val.size > 1:
                val = f'array {val.shape}'
            print(f'    {k}: {old} -> {val}')


if __name__ == '__main__':
    runs = available_runs()
    only = [int(a) for a in sys.argv[1:]]
    missing = [n for n in only if n not in runs]
    if missing:
        sys.exit(f'{missing}: output_<N>, output_<N-1> or eq_tmp_<N> missing in {VICTOR_DIR}')
    for n in only or runs:
        make_settings(n)
