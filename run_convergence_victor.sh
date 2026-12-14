#!/bin/bash
#SBATCH --job-name=conv_victor
#SBATCH --output=conv_victor_%j.out
#SBATCH --error=conv_victor_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=0-12:00:00
#SBATCH --account=FUPA2_REDISMHD
#SBATCH --partition=dcgp_fua_prod
#SBATCH --qos=normal
#SBATCH --mem=200G
#
# Convergence scans of V. Svensson's thesis (Sec. 4.3.1) with the kinetic-only
# solver, in serial, on one coupling step of his run (see
# examples/kinetic_victor_convergence.py). The finest run is the reference.
#
#              here                                         thesis
#   radial     Nr = 2 4 5 6 10 20 40                        2 4 5 6
#   momentum   Np = 50/40 ... 300/220 600/440 1200/880      50/40 ... 300/220
#   time       Nt = 4 8 ... 256 (dt = 1.5e-6 ... 2.4e-8 s)  coupling step 18.3 ... 3.1 us
#
# Fixed values, his: Nr = 6, Np = 150/120, Nt = 62 (dt = 1e-7 s).
#
#   $ sbatch run_convergence_victor.sh
#   $ STEPS="500 1000 3000" SCANS="radial" sbatch run_convergence_victor.sh
#
# STEPS: coupling steps, of 500 1000 2000 2500 3000. TMAX [s]: longer runs
# with the background held fixed (default his coupling step, 6.12e-6 s).

STEPS=${STEPS:-"500"}
SCANS=${SCANS:-"radial momentum time"}
NR_LIST=${NR_LIST:-"2 4 5 6 10 20 40"}
NP_LIST=${NP_LIST:-"50/40 100/80 150/120 200/160 300/220 600/440 1200/880"}
NT_LIST=${NT_LIST:-"4 8 16 32 64 128 256"}
NR0=${NR0:-6}; NP0=${NP0:-150/120}; NT0=${NT0:-62}

DREAM_ROOT=${DREAM_ROOT:-$HOME/DREAM}
HERE=${SLURM_SUBMIT_DIR:-$(dirname $(readlink -f $0))}
OUTDIR=${OUTDIR:-$DREAM_ROOT/build/iface/convergence_victor_${SLURM_JOB_ID:-local}}
DREAMI=$DREAM_ROOT/build/iface/dreami
RUN=${RUN:-"srun --ntasks=1 --cpus-per-task=1"}

if [ -n "$SLURM_JOB_ID" ]; then
    module use /pitagora_work/FUPA2_REDISMHD/fcipolle/modulefiles
    module purge
    module load intel-oneapi-compilers/2024.1.0
    module load intel-oneapi-mpi/2021.12.1
    module load intel-oneapi-mkl/2024.0.0--intel-oneapi-mpi--2021.12.1
    module load hdf5/1.14.3--oneapi--2024.1.0
    module load gmake/4.4.1
    module load ${PETSC_MODULE:-petsc/3.25.2-intelMPI-intel-hypre}
    module load gsl/2.7.1--intel-oneapi-mpi--2021.12.1--oneapi--2024.1.0
    module load cmake/3.27.9
    module load python
fi

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MKL_DYNAMIC=FALSE
export PETSC_OPTIONS=${PETSC_OPTIONS:-"-dream_kinetic_only -dream_scale diag -dream_rbj_ksp_converged_reason -dream_rbj_ksp_rtol 1e-14 -dream_rbj_sub_ksp_rtol 1e-10"}

[ -x $DREAMI ] || { echo "'$DREAMI' not found: build it first." >&2; exit 1; }
mkdir -p $OUTDIR
echo "PETSC_OPTIONS = '$PETSC_OPTIONS'"
echo "Outputs in $OUTDIR"

# run_case <step> <scan> <nr> <np_hot/np_re> <nt>
run_case() {
    local step=$1 scan=$2 nr=$3 nph=${4%/*} npr=${4#*/} nt=$5
    local dir=$OUTDIR/$step/${scan}_nr${nr}_np${nph}-${npr}_nt${nt}
    mkdir -p $dir && cd $dir || return
    if ! python3 $HERE/examples/kinetic_victor_convergence.py $step $nr $nph $npr $nt settings.h5 > settings.log 2>&1; then
        echo "=== $step $scan nr$nr np$4 nt$nt: settings FAILED, see $dir/settings.log"
        return
    fi
    local t0=$(date +%s)
    $RUN $DREAMI settings.h5 > dreami.log 2>&1
    if grep -q "Saved output" dreami.log; then
        echo "=== $step $scan nr$nr np$4 nt$nt: OK in $(($(date +%s) - t0)) s, $(grep -c 'solve converged' dreami.log) of $nt solves converged"
    else
        echo "=== $step $scan nr$nr np$4 nt$nt: FAILED, see $dir/dreami.log"
        rm -f output.h5
    fi
    rm -f settings.h5 petsc_solution_initial*       # the quota is small
}

for step in $STEPS; do
    for scan in $SCANS; do
        case $scan in
            radial)   for nr in $NR_LIST; do run_case $step radial $nr $NP0 $NT0; done ;;
            momentum) for np in $NP_LIST; do run_case $step momentum $NR0 $np $NT0; done ;;
            time)     for nt in $NT_LIST; do run_case $step time $NR0 $NP0 $nt; done ;;
            *)        echo "Unknown scan '$scan'" >&2 ;;
        esac
    done
done

python3 $HERE/convergence_victor.py $OUTDIR --plot $OUTDIR/convergence.png
