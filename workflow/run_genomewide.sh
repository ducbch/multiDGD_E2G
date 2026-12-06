#!/usr/bin/env bash
# run_genomewide.sh: a full genome-wide run with the multidgd-e2g command.
# Trains multiDGD on a genome-wide export folder, silences every gene (gene2peak), and writes
# the link table and the saved model. This is a long GPU job (hours); visualize_run.ipynb
# then only loads the saved model and link table.
#
# Needs multiDGD_E2G installed and its environment active (see ../README.md).
#
# Usage (edit the paths, then run directly or through your scheduler):
#   bash run_genomewide.sh <export_dir> <save_dir> <out.tsv>
# For example, with SLURM:
#   sbatch --account=<acct> --partition=<gpu_partition> --gres=gpu:1 --mem=192G \
#          --time=48:00:00 --cpus-per-task=8 --wrap "bash run_genomewide.sh <export> <save> <out>"
#
# The export folder must cover all genes and peaks and include candidate pairs. Build it with
# multidgd-e2g prep (from .h5ad or .h5mu) or scripts/seurat_to_export.R. For data from more
# than one sample, keep --batch-correct on (it uses the obs column covariate_sample). The
# defaults (500 epochs, 20 predict epochs, 500 background features, seed 0, batches of 8192
# cells) are the ones we use for full runs.

set -eo pipefail
cd "$(dirname "$0")"

INPUT_DIR=${1:?usage: run_genomewide.sh <export_dir> <save_dir> <out.tsv>}
SAVE_DIR=${2:?usage: run_genomewide.sh <export_dir> <save_dir> <out.tsv>}
OUT=${3:?usage: run_genomewide.sh <export_dir> <save_dir> <out.tsv>}

multidgd-e2g link \
  --train \
  --input-dir  "$INPUT_DIR" \
  --save-dir   "$SAVE_DIR" \
  --model-name dgd_cd14_e2g \
  --direction  gene2peak \
  --bg         matched \
  --batch-correct \
  --latent-dim 20 \
  --cell-batch 8192 \
  --out        "$OUT"

echo "Done -> $SAVE_DIR (model) + $OUT (links)"
