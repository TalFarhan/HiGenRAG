#!/usr/bin/env bash
# Sequential full-corpus SciFact ablation: one src.pipeline.run_comparison
# invocation per method. --limit is omitted so each method uses the full
# evidence-filtered SciFact corpus.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

DATASET="scifact"

if [[ -x "${ROOT}/.venv/Scripts/python.exe" ]]; then
  PYTHON="${ROOT}/.venv/Scripts/python.exe"
elif [[ -x "${ROOT}/.venv/bin/python" ]]; then
  PYTHON="${ROOT}/.venv/bin/python"
elif [[ -x "${ROOT}/venv/Scripts/python.exe" ]]; then
  PYTHON="${ROOT}/venv/Scripts/python.exe"
elif [[ -x "${ROOT}/venv/bin/python" ]]; then
  PYTHON="${ROOT}/venv/bin/python"
else
  PYTHON="${PYTHON:-python}"
fi

METHODS=(
  fixed_token
  llm_boundary
  semantic_gmm_multi
  semantic_gmm_multi_forced
  semantic_gmm_local_multi
  semantic_gmm_local_multi_forced
  semantic_gmm_entities
)

trap 'echo; echo "ERROR: SciFact ablation aborted at line ${LINENO} ($(date "+%Y-%m-%d %H:%M:%S"))."' ERR

echo "============================================================"
echo "  SciFact full-corpus ablation"
echo "  Dataset : ${DATASET}"
echo "  Methods : ${#METHODS[@]}"
echo "  Python  : ${PYTHON}"
echo "  Started : $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"

run_method() {
  local method="$1"
  shift
  local extra_args=("$@")

  echo
  echo "============================================================"
  echo "  START  method=${method}"
  echo "  Time   $(date '+%Y-%m-%d %H:%M:%S')"
  if ((${#extra_args[@]})); then
    echo "  Extra  ${extra_args[*]}"
  fi
  echo "============================================================"

  "${PYTHON}" -u -m src.pipeline.run_comparison \
    --dataset "${DATASET}" \
    --methods "${method}" \
    --comparison-json "output/${DATASET}/comparison_report_${method}.json" \
    --comparison-md "output/${DATASET}/comparison_report_${method}.md" \
    "${extra_args[@]}"

  echo "============================================================"
  echo "  DONE   method=${method}"
  echo "  Time   $(date '+%Y-%m-%d %H:%M:%S')"
  echo "============================================================"
}

# Independent chunkers: each writes its own raw_chunks artefact.
echo
echo ">>> Progress: [1/7] fixed_token"
run_method fixed_token

echo
echo ">>> Progress: [2/7] llm_boundary"
run_method llm_boundary

# Global GMM cut (raw key: semantic_gmm_multi). Selective N=3 anchors.
echo
echo ">>> Progress: [3/7] semantic_gmm_multi"
run_method semantic_gmm_multi

# Reuses semantic_gmm_multi raw chunks; forced N=3 topic-anchor coverage.
echo
echo ">>> Progress: [4/7] semantic_gmm_multi_forced (reuse semantic_gmm_multi raw chunks)"
run_method semantic_gmm_multi_forced --skip-chunking

# Per-document (local) GMM cut (raw key: semantic_gmm_local_multi). Selective N=3.
echo
echo ">>> Progress: [5/7] semantic_gmm_local_multi"
run_method semantic_gmm_local_multi

# Reuses semantic_gmm_local_multi raw chunks; forced N=3 topic-anchor coverage.
echo
echo ">>> Progress: [6/7] semantic_gmm_local_multi_forced (reuse semantic_gmm_local_multi raw chunks)"
run_method semantic_gmm_local_multi_forced --skip-chunking

# Reuses semantic_gmm_multi (global) raw chunks; entity-driven anchors.
echo
echo ">>> Progress: [7/7] semantic_gmm_entities (reuse semantic_gmm_multi raw chunks)"
run_method semantic_gmm_entities --skip-chunking

echo
echo "============================================================"
echo "  START  combined evaluation (all 7 methods)"
echo "  Time   $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"

"${PYTHON}" -u -m src.pipeline.run_comparison \
  --dataset "${DATASET}" \
  --methods \
    fixed_token \
    llm_boundary \
    semantic_gmm_multi \
    semantic_gmm_multi_forced \
    semantic_gmm_local_multi \
    semantic_gmm_local_multi_forced \
    semantic_gmm_entities \
  --skip-chunking \
  --skip-enrichment \
  --skip-indexing

echo "============================================================"
echo "  DONE   combined evaluation"
echo "  Time   $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"
echo
echo "All 7 SciFact methods finished. Combined report:"
echo "  output/${DATASET}/comparison_report.json"
echo "  output/${DATASET}/comparison_report.md"
echo "Per-method reports:"
for method in "${METHODS[@]}"; do
  echo "  output/${DATASET}/comparison_report_${method}.json"
done
