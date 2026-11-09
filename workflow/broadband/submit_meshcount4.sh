#!/bin/bash
# 4 Hz MESH-ONLY COUNT: runs the CPU meshing phase (phase A of the two-phase launcher, mesh_only_mode 1, output_mesh 0)
# for the 10 ppw and 8 ppw variants of the 4 Hz case, so the element count, leaf levels and host memory are known
# before a mesh is written. No GPU solve, no mesh file.   sbatch -N 28 submit_meshcount4.sh  (8 of the 36 reservation nodes are drained)
#SBATCH -J Hualien24_meshcount4
#SBATCH -p debug
#SBATCH --reservation=cuda-615-SC
#SBATCH -t 01:30:00
#SBATCH -A ASC26075
#SBATCH --chdir=/scratch/<group>/<user>/hercules/Fault-Inversion/Hualien2024/broadband
#SBATCH -o meshcount4.o%j
#SBATCH -e meshcount4.e%j
set -eo pipefail
umask 077
module reset
set -u
ROOT=$SCRATCH/hercules/Fault-Inversion/Hualien2024/broadband
SOFT=$SCRATCH/software/Hercules_GPU
PSOLVE=$SOFT/quake/forward/psolve
export LD_LIBRARY_PATH=$SCRATCH/software/gsl/2.8-nvhpc-26.5/lib:$SCRATCH/software/proj/9.8.1-nvhpc-26.5/lib:${LD_LIBRARY_PATH:-}
NODES=${SLURM_JOB_NUM_NODES}
MESH_RANKS=${MESH_RANKS:-$((144 * NODES))}
export HERCULES_PHASE_MODE=two-phase HERCULES_MESH_IO_MODE=sharded HERCULES_SRC_DEBUG=0
export OMPI_MCA_pml=ucx UCX_TLS=dc,sm,self
unset OMPI_MCA_btl
log() { echo "[$(date -u +%FT%TZ)] $*"; }
for CASE in ${CASES:-bb4_r16_rs05_dx025_s2 bb4_r16_rs05_dx025_s2_ppw8}; do
    D=$ROOT/cases/$CASE
    test -f $D/inputfiles/parameters_meshonly.in
    cd $D; mkdir -p outputfiles/srctmp outputfiles/stations
    t0=$(date +%s)
    log "mesh-only count: $CASE on $NODES nodes, $MESH_RANKS CPU ranks"
    set +e
    env OMP_NUM_THREADS=1 OCTOR_SETCOM_ALL2ALL=0 mpirun -np $MESH_RANKS --map-by ppr:144:node --bind-to core $PSOLVE inputfiles/parameters_meshonly.in > meshonly.o$SLURM_JOB_ID 2> meshonly.e$SLURM_JOB_ID
    rc=$?; set -e
    log "psolve rc=$rc after $(( $(date +%s) - t0 )) s"
    grep -i "Total elements\|leaf level\|acoustic elements\|topo elements\|CPML:.*globally\|Timer: Octor\|Elements/PE" meshonly.o$SLURM_JOB_ID | head -14
    tail -3 meshonly.e$SLURM_JOB_ID
done
log "sacct memory: $(sacct -j $SLURM_JOB_ID --format=JobID,MaxRSS,MaxRSSNode -P -n | tail -2 | tr '\n' ' ')"
