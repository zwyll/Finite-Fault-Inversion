#!/bin/bash
# v2 (2026-11-06): 128 nodes on the open debug partition as job 82704 (reservation cuda-615-SC had only 34 of 36 nodes usable: c121-001/002 drained), root recip_runs_v2, 509 receivers (USGS + cwa_ese + cwa_nw planes), rebuilt model with 100 m top sub-layers.
# PREPARED ONLY - NOT SUBMITTED. Review before launching.
#
# Runs a contiguous slice of case-list.txt (reciprocity FORCE runs, one per
# station and force direction, plus the final SRFH validation run) sequentially
# inside one allocation.
# The first case that runs while shared/mesh.e is missing generates the mesh
# (unified launcher, parameters_meshgen.in); every later case imports it
# (direct Phase-B mpirun, parameters.in), as in the proven
# Izmir_reciprocity_inversion_20261015_1hz serial workflow.
#
#   sbatch submit_gf_batch.sh                                        # all cases (mesh + imports)
#   sbatch --export=ALL,CASE_FROM=1,CASE_TO=3 submit_gf_batch.sh     # pilot: one station (X,Y,Z)
#   sbatch --export=ALL,CASE_FROM=4,CASE_TO=300 submit_gf_batch.sh   # a slice (completed cases are skipped)
#   CASE_LIST=/path/other-list.txt may be exported as well.
# The loop stops launching new cases when the remaining wall time is shorter
# than twice the longest case so far (TIME_GUARD_MIN_S at least); simply
# resubmit the same command to continue: cases with completion.json are
# skipped.  A case that was cut off (station output without completion.json)
# aborts the job unless RERUN_PARTIAL=1 is exported, which moves its
# outputfiles aside (outputfiles.partial.<time>) and reruns it.
#
#SBATCH -J Hualien24_recip_v2
#SBATCH -p debug
#SBATCH -N 128
#SBATCH -n 18432
#SBATCH -t 14:00:00
#SBATCH -A ASC26075
#SBATCH --chdir=/scratch/<group>/<user>/hercules/Fault-Inversion/Hualien2024/recip_runs_v2
#SBATCH -o batch.o%j
#SBATCH -e batch.e%j
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=wzhang@tacc.utexas.edu
set -eo pipefail
umask 077
module reset            # default modules only (AGENTS.md, 2026-10-23)
set -u

ROOT="${ROOT:-$SCRATCH/hercules/Fault-Inversion/Hualien2024/recip_runs_v2}"   # override with --export=ALL,ROOT=... (and sbatch --chdir=...) for isolated tests
SOFT=$SCRATCH/software/Hercules_GPU
export PSOLVE_BIN="${PSOLVE_BIN:-$SOFT/quake/forward/psolve}"
LAUNCHER="${LAUNCHER:-$SOFT/run_phaseA_phaseB.sh}"
export LD_LIBRARY_PATH=$SCRATCH/software/gsl/2.8-nvhpc-26.5/lib:$SCRATCH/software/proj/9.8.1-nvhpc-26.5/lib:${LD_LIBRARY_PATH:-}

MESH_RANKS="${MESH_RANKS:-18432}"      # Phase-A (CPU meshing) ranks, 144/node
GPU_RANKS="${GPU_RANKS:-512}"          # Phase-B (GPU solver) ranks, 4/node
export OMP_NUM_THREADS=35 OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1
export PHASE_A_OMP_NUM_THREADS=1 PHASE_B_OMP_NUM_THREADS=35
export HERCULES_MESH_IO_MODE=mpiio HERCULES_PLANE_IO_MODE=mpiio IO_PES=0
export HERCULES_SRC_DEBUG=1            # logs mu, area, M0 and the UTM-corrected strike per source
export UNIFIED_MPI_ARGS="${UNIFIED_MPI_ARGS:---hetero-nodes --bind-to none}"   # required on Horizon since 2026-10-25
PHASE_B_DIRECT_MPI_ARGS="${PHASE_B_DIRECT_MPI_ARGS:---map-by ppr:4:node:PE=35 --bind-to core --rank-by slot}"
# Launcher tuning defaults, replicated for the direct import launches.
export HERCULES_ADJUST_ASSIGN_OMP=1 HERCULES_ADJUST_DIST_OMP=1
export HERCULES_SPARSE_CLEAR_MODE=full HERCULES_FULL_CLEAR_OMP=1
export HERCULES_STATION_IO_OMP=1 HERCULES_STATION_ROUTE_MODE=interval
export HERCULES_PLANE_IO_OMP=1 HERCULES_CONTRIB_PACK_OMP=1 HERCULES_CONTRIB_UNPACK_OMP=1
export HERCULES_CONTRIB_RECV_MODE=waitsome HERCULES_SPARSE_UPLOAD_MODE=dense
export OMPI_MCA_pml=ucx UCX_TLS=dc,sm,self,cuda_copy,cuda_ipc
unset OMPI_MCA_btl HERCULES_UNIFIED_PHASE_B_RANKS HERCULES_UNIFIED_PHASE_A_OMP_THREADS HERCULES_UNIFIED_PHASE_B_OMP_THREADS

CASE_LIST="${CASE_LIST:-$ROOT/case-list.txt}"
NCASES=$(grep -c . "$CASE_LIST")
CASE_FROM="${CASE_FROM:-1}"
CASE_TO="${CASE_TO:-$NCASES}"
MESH="$ROOT/shared/mesh.e"
MESH_ID="$ROOT/shared/mesh-identity.txt"
STATUS="$ROOT/status.${SLURM_JOB_ID}.tsv"
mkdir -p "$ROOT/logs"

log() { echo "[$(date -u +%FT%TZ)] $*"; }
mark() { printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$1" "$2" >> "$STATUS"; }
to_seconds() {   # D-HH:MM:SS | HH:MM:SS | MM:SS | MM  ->  seconds
    local t=$1 d=0; [[ $t == *-* ]] && { d=${t%%-*}; t=${t#*-}; }
    local IFS=: a; read -r -a a <<< "$t"
    case ${#a[@]} in 3) echo $(( d*86400 + 10#${a[0]}*3600 + 10#${a[1]}*60 + 10#${a[2]} ));;
                     2) echo $(( d*86400 + 10#${a[0]}*60 + 10#${a[1]} ));;
                     *) echo $(( d*86400 + 10#${a[0]}*60 ));; esac
}
LIMIT_S=$(to_seconds "$(squeue -h -j "$SLURM_JOB_ID" -o %l 2>/dev/null || echo 14:00:00)")
TIME_GUARD_MIN_S="${TIME_GUARD_MIN_S:-900}"
longest_case_s=0

# ---------------- preflight ----------------
case_name=preflight
trap 'rc=$?; if (( rc != 0 )); then mark "$case_name" "FAILED rc=$rc"; fi' EXIT
test "${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-0}}" -eq 128
test -x "$PSOLVE_BIN" && test -x "$LAUNCHER"
test -d "$ROOT/shared/materialfiles" && test -d "$ROOT/shared/topography"
test -s "$CASE_LIST"
(( CASE_FROM >= 1 && CASE_TO >= CASE_FROM && CASE_TO <= NCASES ))
module list > "$ROOT/logs/modules.${SLURM_JOB_ID}.txt" 2>&1
ldd "$PSOLVE_BIN" > "$ROOT/logs/solver-libraries.${SLURM_JOB_ID}.txt"
if grep -q 'not found' "$ROOT/logs/solver-libraries.${SLURM_JOB_ID}.txt"; then
    cat "$ROOT/logs/solver-libraries.${SLURM_JOB_ID}.txt" >&2; exit 1
fi
ompi_info --parsable --all > "$ROOT/logs/ompi_info.${SLURM_JOB_ID}.txt"
grep -q 'mpi_built_with_cuda_support:value:true' "$ROOT/logs/ompi_info.${SLURM_JOB_ID}.txt"
scontrol show job "$SLURM_JOB_ID" > "$ROOT/logs/allocation.${SLURM_JOB_ID}.txt"
sed -n "${CASE_FROM},${CASE_TO}p" "$CASE_LIST" > "$ROOT/logs/cases.${SLURM_JOB_ID}.txt"
while IFS= read -r c; do test -f "$ROOT/cases/$c/inputfiles/parameters.in"; done < "$ROOT/logs/cases.${SLURM_JOB_ID}.txt"
log "Slice ${CASE_FROM}-${CASE_TO} of ${NCASES} cases from $CASE_LIST; mesh present: $([ -s "$MESH" ] && echo yes || echo no)"
mark preflight OK

# ---------------- serial case loop ----------------
index=0
while IFS= read -r case_name <&3; do
    index=$((index + 1))
    case_dir="$ROOT/cases/$case_name"
    if [ -f "$case_dir/completion.json" ]; then
        log "Skipping $case_name (completion.json exists)"; mark "$case_name" SKIPPED; continue
    fi
    if ls "$case_dir"/outputfiles/stations/station.* >/dev/null 2>&1; then
        if [ "${RERUN_PARTIAL:-0}" = "1" ]; then
            aside="$case_dir/outputfiles.partial.$(date -u +%Y%m%dT%H%M%SZ)"
            log "Moving partial output of $case_name to $aside"; mv "$case_dir/outputfiles" "$aside"
        else
            echo "ERROR: $case_name has station output but no completion.json; inspect/clean it first (or export RERUN_PARTIAL=1)" >&2
            exit 1
        fi
    fi
    # time budget: do not start a case that may not finish before the wall limit
    need=$(( longest_case_s * 2 )); (( need < TIME_GUARD_MIN_S )) && need=$TIME_GUARD_MIN_S
    [ -s "$MESH" ] || need=$(( need + 1800 ))
    if (( SECONDS + need > LIMIT_S )); then
        log "Stopping before $case_name: ${SECONDS}s elapsed, need ~${need}s, limit ${LIMIT_S}s. Resubmit to continue."
        mark "$case_name" "DEFERRED time budget"; break
    fi
    mkdir -p "$case_dir/outputfiles/stations" "$case_dir/outputfiles/srctmp"
    mark "$case_name" STARTED
    case_t0=$SECONDS
    log "Starting $index/$((CASE_TO - CASE_FROM + 1)): $case_name"
    if [ ! -s "$MESH" ]; then
        log "  shared/mesh.e missing -> unified mesh generation + solve (${MESH_RANKS} mesh ranks, ${GPU_RANKS} GPU ranks)"
        ( cd "$case_dir"
          export HERCULES_PHASE_MODE=unified
          "$LAUNCHER" "$MESH_RANKS" "$GPU_RANKS" inputfiles/parameters_meshgen.in
        ) </dev/null > "$case_dir/run.o${SLURM_JOB_ID}" 2> "$case_dir/run.e${SLURM_JOB_ID}"
        test -s "$MESH"
        stat -c '%s %Y' "$MESH" > "$MESH_ID"
        log "  mesh archive written: $(cat "$MESH_ID")"
        mode=meshgen
    else
        test -s "$MESH_ID"
        if [ "$(stat -c '%s %Y' "$MESH")" != "$(cat "$MESH_ID")" ]; then
            echo "ERROR: shared/mesh.e size/mtime changed since generation" >&2; exit 1
        fi
        ( cd "$case_dir"
          export HERCULES_PHASE_MODE=two-phase
          # shellcheck disable=SC2086
          mpirun -np "$GPU_RANKS" $PHASE_B_DIRECT_MPI_ARGS "$PSOLVE_BIN" inputfiles/parameters.in
        ) </dev/null > "$case_dir/run.o${SLURM_JOB_ID}" 2> "$case_dir/run.e${SLURM_JOB_ID}"
        mode=import
    fi
    python3 "$ROOT/check_case.py" "$case_dir" "$SLURM_JOB_ID" "$mode"
    case_s=$(( SECONDS - case_t0 ))
    if [ "$mode" = import ] && (( case_s > longest_case_s )); then longest_case_s=$case_s; fi
    mark "$case_name" "COMPLETED $mode ${case_s}s"
    log "Finished $case_name ($mode) in ${case_s}s"
done 3< "$ROOT/logs/cases.${SLURM_JOB_ID}.txt"
case_name=done
remaining=0
while IFS= read -r c; do [ -f "$ROOT/cases/$c/completion.json" ] || remaining=$((remaining + 1)); done < "$ROOT/logs/cases.${SLURM_JOB_ID}.txt"
log "Slice ${CASE_FROM}-${CASE_TO} finished: $index cases visited, $remaining of the slice still without completion.json."
mark summary "remaining=$remaining"
