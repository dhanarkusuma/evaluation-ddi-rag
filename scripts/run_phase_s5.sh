#!/usr/bin/env bash
# Backward-compatible Phase S5 Wrapper delegating to split pipeline scripts:
#   - scripts/run_predict.sh (Prediction Plane: Retrieval + Shared Generation + Verification)
#   - scripts/run_judge.sh   (Judge & Audit Plane: Blind LLM Judge + Offline Report + Human Audit)
#
# Preferred direct usage:
#   ./scripts/run_predict.sh {status|retrieve-all|generate|verify|preview-eval|all}
#   ./scripts/run_judge.sh   {status|preflight|judge|report|export-audit|score-audit|all}

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREDICT_SCRIPT="$SCRIPT_DIR/run_predict.sh"
JUDGE_SCRIPT="$SCRIPT_DIR/run_judge.sh"

ACTION="${1:-status}"
echo "[NOTE] scripts/run_phase_s5.sh is a compatibility wrapper. Prefer scripts/run_predict.sh and scripts/run_judge.sh directly." >&2

case "$ACTION" in
    status)
        "$PREDICT_SCRIPT" status
        "$JUDGE_SCRIPT" status
        ;;
    stage1)   "$PREDICT_SCRIPT" retrieve-hybrid-5-3 ;;
    stage2)   "$PREDICT_SCRIPT" retrieve-hybrid-8-6 ;;
    stage3)   "$PREDICT_SCRIPT" retrieve-kg ;;
    stage4)
        "$PREDICT_SCRIPT" generate
        "$PREDICT_SCRIPT" verify
        ;;
    stage5a)  "$PREDICT_SCRIPT" preview-eval ;;
    stage5b)  "$JUDGE_SCRIPT" judge ;;
    stage5c)  "$JUDGE_SCRIPT" report ;;
    stage5)
        "$JUDGE_SCRIPT" judge
        "$JUDGE_SCRIPT" report
        ;;
    stage6)   "$JUDGE_SCRIPT" export-audit ;;
    continue|all)
        "$PREDICT_SCRIPT" all
        "$JUDGE_SCRIPT" all
        ;;
    *)
        echo "Usage: $0 {status|stage1|stage2|stage3|stage4|stage5a|stage5b|stage5c|stage5|stage6|continue}" >&2
        exit 1
        ;;
esac
