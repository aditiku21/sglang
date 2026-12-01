#!/usr/bin/env bash
# Submit one point: scripts/run_point.sh recipes/<workload> [extra sbatch args]
# Needs: SLURM_ACCOUNT, SLURM_PARTITION, HF_HUB (hub cache holding the checkpoint snapshot), RUNS (writable root for run directories).
set -euo pipefail
P=${1:?point folder}; shift || true
: "${SLURM_ACCOUNT:?}" "${SLURM_PARTITION:?}" "${HF_HUB:?}" "${RUNS:?}"
P=$(cd "$P" && pwd); name=$(basename "$(dirname "$P")")-$(basename "$P")
export RUN_DIR="$RUNS/$name-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN_DIR"; cp "$P"/*.sh "$P"/job.sbatch "$RUN_DIR"/
# the sbatch header cannot expand variables: substitute account/partition into a copy
sed -e "s|\$SLURM_ACCOUNT|$SLURM_ACCOUNT|" -e "s|\$SLURM_PARTITION|$SLURM_PARTITION|" "$P/job.sbatch" > "$RUN_DIR/job.sbatch"
jid=$(cd "$RUN_DIR" && sbatch --parsable --export=ALL,RUN_DIR="$RUN_DIR",HF_HUB="$HF_HUB" --output="$RUN_DIR/slurm-%j.out" "$@" job.sbatch)
echo "$jid $name $RUN_DIR" | tee -a "$RUNS/submitted.txt"
