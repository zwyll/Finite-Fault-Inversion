#!/bin/bash
# Stage the generated reciprocity cases to Horizon (no job submission).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REMOTE=<user>@staff.horizon.tacc.utexas.edu
RROOT=/scratch/<group>/<user>/hercules/Fault-Inversion/Hualien2024/recip_runs
EXAMPLE=/scratch/<group>/<user>/hercules/Fault-Inversion/Hualien2024/inputfiles

ssh "$REMOTE" "set -e; mkdir -p $RROOT/shared $RROOT/cases
  [ -d $RROOT/shared/materialfiles ] || cp -r $EXAMPLE/materialfiles $RROOT/shared/
  [ -d $RROOT/shared/topography ]  || cp -r $EXAMPLE/topography  $RROOT/shared/
  find $RROOT/shared -name '._*' -delete -o -name .DS_Store -delete"
# Inputs only; never touch outputs/results that may already exist remotely.
rsync -a --exclude 'outputfiles' --exclude 'run.*' --exclude 'completion*.json' \
      "$HERE/build/" "$REMOTE:$RROOT/"
rsync -a "$HERE/runtime/" "$HERE/README.md" "$HERE/stations.txt" "$HERE/stations_all.csv" \
      "$HERE/make_reciprocity_cases.py" "$HERE/select_stations.py" "$HERE/assemble_gf.py" "$REMOTE:$RROOT/"
rsync -a --exclude 'fit.log' --exclude '*.json' "$HERE/model_frame/" "$REMOTE:$RROOT/model_frame/"
rsync -a --include 'build_model.py' --exclude '*' "$HERE/model_build/" "$REMOTE:$RROOT/model_build/"
ssh "$REMOTE" "chmod 700 $RROOT/submit_gf_batch.sh $RROOT/check_case.py; cd $RROOT && ls && echo cases: \$(ls cases | wc -l) && du -sh shared cases"
