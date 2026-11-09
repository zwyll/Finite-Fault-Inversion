#!/bin/bash
# 4 Hz broadband run of a generated SRFH rupture on the debug partition WITHOUT the reservation (10 ppw, 24.5 G elements).
# If shared_4hz/mesh.e is missing, the job generates the 4 Hz mesh and solves in one unified launch
# (CPU meshing ranks 144/node + GPU ranks 4/node, parameters_meshgen.in, writes shared_4hz/mesh.e);
# otherwise it imports the mesh and solves (parameters.in), as the 1 Hz submit_bb.sh does.
#   sbatch -N 96 --export=ALL,CASE=bb4_r16_rs05_dx025_s2 submit_bb4_noresv.sh   (user 12:30 pm CST 11-08: "rerun with whatever nodes are needed without using the reservation, ppw 10")
#   MESHDIR=<dir under broadband/> selects another 4 Hz mesh (default shared_4hz), e.g. shared_4hz_ppw8 for the 8 ppw variant.
# Derived from submit_bb2.sh (2 Hz). 4 Hz: 36 reservation nodes; MESHDIR=shared_4hz_ppw8 for the 8 ppw variant.
#SBATCH -J Hualien24_bb4nr
#SBATCH -p debug
#SBATCH -t 05:00:00
#SBATCH -A ASC26075
#SBATCH --chdir=/scratch/<group>/<user>/hercules/Fault-Inversion/Hualien2024/broadband
#SBATCH -o bb4.o%j
#SBATCH -e bb4.e%j
set -eo pipefail
umask 077
module reset
set -u
ROOT=$SCRATCH/hercules/Fault-Inversion/Hualien2024/broadband
SOFT=$SCRATCH/software/Hercules_GPU
PSOLVE=$SOFT/quake/forward/psolve
LAUNCHER=$SOFT/run_phaseA_phaseB.sh
export PSOLVE_BIN=$PSOLVE
export LD_LIBRARY_PATH=$SCRATCH/software/gsl/2.8-nvhpc-26.5/lib:$SCRATCH/software/proj/9.8.1-nvhpc-26.5/lib:${LD_LIBRARY_PATH:-}
CASE=${CASE:?CASE=<case dir name>}
NODES=${SLURM_JOB_NUM_NODES}
GPU_RANKS=$((4 * NODES))
MESH_RANKS=${MESH_RANKS:-$((144 * NODES))}
export OMP_NUM_THREADS=35 OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1
export PHASE_A_OMP_NUM_THREADS=1 PHASE_B_OMP_NUM_THREADS=35
export HERCULES_MESH_IO_MODE=mpiio HERCULES_PLANE_IO_MODE=mpiio IO_PES=0 HERCULES_SRC_DEBUG=1
export HERCULES_ADJUST_ASSIGN_OMP=1 HERCULES_ADJUST_DIST_OMP=1 HERCULES_SPARSE_CLEAR_MODE=full HERCULES_FULL_CLEAR_OMP=1
export HERCULES_STATION_IO_OMP=1 HERCULES_STATION_ROUTE_MODE=interval HERCULES_PLANE_IO_OMP=1
export HERCULES_CONTRIB_PACK_OMP=1 HERCULES_CONTRIB_UNPACK_OMP=1 HERCULES_CONTRIB_RECV_MODE=waitsome HERCULES_SPARSE_UPLOAD_MODE=dense
export UNIFIED_MPI_ARGS="${UNIFIED_MPI_ARGS:---hetero-nodes --bind-to none}"
export OMPI_MCA_pml=ucx UCX_TLS=dc,sm,self,cuda_copy,cuda_ipc
unset OMPI_MCA_btl HERCULES_UNIFIED_PHASE_B_RANKS HERCULES_UNIFIED_PHASE_A_OMP_THREADS HERCULES_UNIFIED_PHASE_B_OMP_THREADS
log() { echo "[$(date -u +%FT%TZ)] $*"; }
D=$ROOT/cases/$CASE
MESHDIR=${MESHDIR:-shared_4hz}
MESH=$ROOT/$MESHDIR/mesh.e
mkdir -p $ROOT/$MESHDIR
test -f $D/inputfiles/parameters.in && test -f $D/inputfiles/parameters_meshgen.in && test -f $D/inputfiles/sourcefiles/source.in
test -d $ROOT/shared/materialfiles && test -d $ROOT/shared/topography && test -d $ROOT/$MESHDIR
test -x $PSOLVE && test -x $LAUNCHER
cd $D
mkdir -p outputfiles/srctmp outputfiles/stations
nvidia-smi --query-gpu=index,name,memory.total --format=csv 2>&1 | head -3
scontrol show job $SLURM_JOB_ID > allocation.$SLURM_JOB_ID.txt
t0=$(date +%s)
if [ ! -s $MESH ]; then
    log "case $CASE on $NODES nodes: 4 Hz mesh missing -> unified mesh generation + solve ($MESH_RANKS mesh ranks, $GPU_RANKS GPU ranks) -> $MESH"
    export HERCULES_PHASE_MODE=unified
    set +e
    $LAUNCHER $MESH_RANKS $GPU_RANKS inputfiles/parameters_meshgen.in > run.o$SLURM_JOB_ID 2> run.e$SLURM_JOB_ID
    rc=$?; set -e
    mode=meshgen
    [ -s $MESH ] && stat -c '%s %Y' $MESH > $ROOT/$MESHDIR/mesh-identity.txt
else
    log "case $CASE on $NODES nodes ($GPU_RANKS GPU ranks), importing $MESH"
    export HERCULES_PHASE_MODE=two-phase
    set +e
    mpirun -np $GPU_RANKS --map-by ppr:4:node:PE=35 --bind-to core --rank-by slot $PSOLVE inputfiles/parameters.in > run.o$SLURM_JOB_ID 2> run.e$SLURM_JOB_ID
    rc=$?; set -e
    mode=import
fi
log "psolve rc=$rc ($mode) after $(( $(date +%s) - t0 )) s; station files: $(ls outputfiles/stations | wc -l); mesh: $(ls -la $MESH 2>/dev/null || echo none)"
grep -i "Total elements\|Total Wall Clock\|Timer: Octor Extractmesh\|Timer: Mesh Out\|Timer: Solver:\|maximum used" run.o$SLURM_JOB_ID | head -12
[ $rc -eq 0 ] && echo "{\"job\": $SLURM_JOB_ID, \"nodes\": $NODES, \"ranks\": $GPU_RANKS, \"mode\": \"$mode\", \"mesh\": \"$MESHDIR\", \"seconds\": $(( $(date +%s) - t0 ))}" > completion.json
exit $rc
