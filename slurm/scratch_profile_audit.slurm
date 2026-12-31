#!/bin/bash
#SBATCH --job-name=scratch-profile-du-audit
#SBATCH --output=/cosmos/nfs/home/l1joseph/knightGPT/.worktrees/qiita-knightgpt-webui-deploy/logs/%x_%j.out
#SBATCH --error=/cosmos/nfs/home/l1joseph/knightGPT/.worktrees/qiita-knightgpt-webui-deploy/logs/%x_%j.err
#SBATCH --partition=cluster
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00

# Read-only storage audit: bounded depth-1 du on the four directories under
# Leo's Vast scratch flagged as possibly belonging to the knightGPT project.
# Does not delete, move, or modify anything.

SCRATCH=/cosmos/vast/scratch/l1joseph

for dir in knightgpt hf_cache nemo2-ckpts openwebui; do
    echo "=== $dir (depth 1) ==="
    du -h --max-depth=1 "$SCRATCH/$dir" 2>&1
    echo
done

echo "=== hf_cache evo2 weight files (individual sizes) ==="
ls -lh "$SCRATCH/hf_cache"/*.pt 2>&1
