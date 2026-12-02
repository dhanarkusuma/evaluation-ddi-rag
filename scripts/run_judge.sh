#!/usr/bin/env bash
# Blind LLM-as-a-Judge & Clinical Audit Orchestrator for evaluation-ddi-rag
# Runs 100% WITHOUT Docker containers (Milvus/Neo4j are NOT needed here).
# Consumes immutable prediction JSONL files produced by scripts/run_predict.sh.
#
# Usage:
#   ./scripts/run_judge.sh status        # Inspect prediction readiness, judge cache & audit artifacts
#   ./scripts/run_judge.sh preflight     # Validate predictions + run `judge-qa --dry-run` (0 API calls)
#   ./scripts/run_judge.sh judge         # Execute isolated Blind LLM Judge (`judge-qa`) -> judge_eval.jsonl
#   ./scripts/run_judge.sh report        # Assemble final report offline (`evaluate-qa --judge-results`, 0 API calls)
#   ./scripts/run_judge.sh export-audit  # Export 50-sample blinded CSV for clinician review
#   ./scripts/run_judge.sh score-audit   # Compute Cohen's kappa after clinician completes human_audit.csv
#   ./scripts/run_judge.sh all           # Run preflight -> judge -> report -> export-audit

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

BENCHMARK="${BENCHMARK:-qa_benchmark.jsonl}"
ENV_FILE="${ENV_FILE:-.env}"
OUT_DIR="${OUT_DIR:-outputs}"
REPORT_DIR="${REPORT_DIR:-reports}"
SYSTEMS="${SYSTEMS:-hybrid_k2_5_3 hybrid_k2_8_6 kg_ddi no_rag}"
AUDIT_SYSTEMS="${AUDIT_SYSTEMS:-}"
JUDGE_FILE="${JUDGE_FILE:-$OUT_DIR/judge_eval.jsonl}"
JUDGE_MANIFEST="${JUDGE_MANIFEST:-$OUT_DIR/judge_manifest.json}"
JUDGE_WORKERS="${JUDGE_WORKERS:-4}"
JUDGE_PROVIDER="${JUDGE_PROVIDER:-}"
JUDGE_MODEL="${JUDGE_MODEL:-}"
JUDGE_SEED="${JUDGE_SEED:-}"
JUDGE_JSON_MODE="${JUDGE_JSON_MODE:-}"
JUDGE_REASONING_EFFORT="${JUDGE_REASONING_EFFORT:-}"
JUDGE_MAX_TOKENS="${JUDGE_MAX_TOKENS:-}"
JUDGE_STALE_POLICY="${JUDGE_STALE_POLICY:-rejudge}"
JUDGE_FORCE_REJUDGE="${JUDGE_FORCE_REJUDGE:-false}"
HUMAN_AUDIT_N="${HUMAN_AUDIT_N:-50}"
HUMAN_AUDIT_SEED="${HUMAN_AUDIT_SEED:-42}"

if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
    PY_CMD=("$ROOT_DIR/.venv/bin/python")
else
    PY_CMD=(uv run python)
fi

count_unique_ids() {
    local target_file="$1"
    "${PY_CMD[@]}" - "$target_file" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
if not p.is_file():
    print(0)
    raise SystemExit(0)
ids = set()
with p.open("r", encoding="utf-8") as f:
    for line in f:
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            qid = obj.get("query_id") if isinstance(obj, dict) else None
            if qid:
                ids.add(str(qid))
        except Exception:
            continue
print(len(ids))
PY
}

judge_checkpoint_summary() {
    local target_file="$1"
    "${PY_CMD[@]}" - "$target_file" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
if not p.is_file():
    print("0 unique (0 fallbacks, 0 legacy)")
    raise SystemExit(0)
latest = {}
with p.open("r", encoding="utf-8") as f:
    for line in f:
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if not isinstance(obj, dict):
                continue
            qid = str(obj.get("query_id", "")).strip()
            sys_n = str(obj.get("system_name", "")).strip()
            if qid and sys_n:
                latest[(sys_n, qid)] = obj
        except Exception:
            continue
fb = sum(
    1
    for r in latest.values()
    if bool(r.get("parse_fallback"))
    or str(r.get("rationale", "")).startswith("Parse fallback:")
)
leg = sum(1 for r in latest.values() if not r.get("input_hash"))
print(f"{len(latest)} unique ({fb} fallbacks, {leg} legacy)")
PY
}

count_csv_data_rows() {
    local csv_file="$1"
    "${PY_CMD[@]}" - "$csv_file" <<'PY'
import csv, pathlib, sys
p = pathlib.Path(sys.argv[1])
if not p.is_file():
    print(0)
    raise SystemExit(0)
with p.open("r", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
print(len(rows))
PY
}

build_system_mappings() {
    local target_systems="$1"
    local mappings=()
    local sys
    for sys in $target_systems; do
        mappings+=("${sys}=${OUT_DIR}/qa_${sys}.jsonl")
    done
    printf '%s\n' "${mappings[@]}"
}

resolve_audit_systems() {
    if [[ -n "$AUDIT_SYSTEMS" ]]; then
        echo "$AUDIT_SYSTEMS"
        return 0
    fi
    local non_norag=()
    local sys
    for sys in $SYSTEMS; do
        if [[ "$sys" != "no_rag" ]]; then
            non_norag+=("$sys")
        fi
    done
    if [[ "${#non_norag[@]}" -gt 0 ]]; then
        echo "${non_norag[*]}"
    else
        echo "$SYSTEMS"
    fi
}

build_judge_cli_args() {
    local args=(
        --benchmark "$BENCHMARK"
        --out "$JUDGE_FILE"
        --manifest-out "$JUDGE_MANIFEST"
        --workers "$JUDGE_WORKERS"
        --stale-policy "$JUDGE_STALE_POLICY"
        --env-file "$ENV_FILE"
    )
    if [[ -n "$JUDGE_PROVIDER" ]]; then
        args+=(--provider "$JUDGE_PROVIDER")
    fi
    if [[ -n "$JUDGE_MODEL" ]]; then
        args+=(--model "$JUDGE_MODEL")
    fi
    if [[ -n "$JUDGE_SEED" ]]; then
        args+=(--seed "$JUDGE_SEED")
    fi
    if [[ -n "$JUDGE_JSON_MODE" ]]; then
        args+=(--json-mode "$JUDGE_JSON_MODE")
    fi
    if [[ -n "$JUDGE_REASONING_EFFORT" ]]; then
        args+=(--reasoning-effort "$JUDGE_REASONING_EFFORT")
    fi
    if [[ -n "$JUDGE_MAX_TOKENS" ]]; then
        args+=(--max-tokens "$JUDGE_MAX_TOKENS")
    fi
    if [[ "$JUDGE_FORCE_REJUDGE" == "true" || "$JUDGE_FORCE_REJUDGE" == "1" ]]; then
        args+=(--force-rejudge)
    fi
    printf '%s\n' "${args[@]}"
}

show_status() {
    local target_n sys_count expected_judge
    target_n="$(count_unique_ids "$BENCHMARK")"
    sys_count=0
    local sys
    for sys in $SYSTEMS; do
        sys_count=$((sys_count + 1))
    done
    expected_judge=$((target_n * sys_count))

    echo "======================================================================"
    echo " Blind Judge & Audit Checkpoint Status (Zero-Docker Plane)"
    echo " Benchmark: $BENCHMARK ($target_n queries x $sys_count arms = $expected_judge tasks)"
    echo "======================================================================"
    for sys in $SYSTEMS; do
        local qa_f="$OUT_DIR/qa_${sys}.jsonl"
        printf "  %-44s : %s / %s\n" "Input Prediction [$sys]" "$(count_unique_ids "$qa_f")" "$target_n"
    done
    printf "  %-44s : %s / %s expected\n" "Blind Judge ($JUDGE_FILE)" "$(judge_checkpoint_summary "$JUDGE_FILE")" "$expected_judge"
    if [[ -f "$JUDGE_MANIFEST" ]]; then
        printf "  %-44s : READY (%s)\n" "Judge Manifest" "$JUDGE_MANIFEST"
    else
        printf "  %-44s : PENDING\n" "Judge Manifest"
    fi
    if [[ -f "$REPORT_DIR/comparative_report.json" ]]; then
        printf "  %-44s : READY (%s/comparative_report.md)\n" "Final Comparative Report" "$REPORT_DIR"
    else
        printf "  %-44s : PENDING\n" "Final Comparative Report"
    fi
    if [[ -f "$REPORT_DIR/human_audit.csv" ]]; then
        printf "  %-44s : READY (%s samples)\n" "Blinded Human Audit CSV" "$(count_csv_data_rows "$REPORT_DIR/human_audit.csv")"
    else
        printf "  %-44s : PENDING\n" "Blinded Human Audit CSV"
    fi
    if [[ -f "$REPORT_DIR/human_audit_agreement.json" ]]; then
        printf "  %-44s : READY (%s/human_audit_agreement.json)\n" "Human vs Judge Kappa Sign-Off" "$REPORT_DIR"
    else
        printf "  %-44s : PENDING\n" "Human vs Judge Kappa Sign-Off"
    fi
    echo "----------------------------------------------------------------------"
}

run_preflight() {
    local sys_args=()
    while IFS= read -r line; do
        [[ -n "$line" ]] && sys_args+=("$line")
    done < <(build_system_mappings "$SYSTEMS")

    uv run evaluation-ddi-rag verify-predictions \
        --benchmark "$BENCHMARK" \
        --systems "${sys_args[@]}" \
        --no-manifest

    local judge_args=()
    while IFS= read -r line; do
        [[ -n "$line" ]] && judge_args+=("$line")
    done < <(build_judge_cli_args)

    uv run evaluation-ddi-rag judge-qa \
        --systems "${sys_args[@]}" \
        "${judge_args[@]}" \
        --dry-run
}

run_judge() {
    mkdir -p "$(dirname "$JUDGE_FILE")"
    local sys_args=()
    while IFS= read -r line; do
        [[ -n "$line" ]] && sys_args+=("$line")
    done < <(build_system_mappings "$SYSTEMS")

    local judge_args=()
    while IFS= read -r line; do
        [[ -n "$line" ]] && judge_args+=("$line")
    done < <(build_judge_cli_args)

    uv run evaluation-ddi-rag judge-qa \
        --systems "${sys_args[@]}" \
        "${judge_args[@]}"
}

run_report() {
    mkdir -p "$REPORT_DIR"
    local sys_args=()
    while IFS= read -r line; do
        [[ -n "$line" ]] && sys_args+=("$line")
    done < <(build_system_mappings "$SYSTEMS")

    uv run evaluation-ddi-rag evaluate-qa \
        --benchmark "$BENCHMARK" \
        --systems "${sys_args[@]}" \
        --judge-results "$JUDGE_FILE" \
        --out "$REPORT_DIR/comparative_report.json" \
        --env-file "$ENV_FILE"
}

run_export_audit() {
    mkdir -p "$REPORT_DIR"
    local audit_sys
    audit_sys="$(resolve_audit_systems)"
    local sys_args=()
    while IFS= read -r line; do
        [[ -n "$line" ]] && sys_args+=("$line")
    done < <(build_system_mappings "$audit_sys")

    uv run evaluation-ddi-rag export-human-audit \
        --benchmark "$BENCHMARK" \
        --systems "${sys_args[@]}" \
        --n "$HUMAN_AUDIT_N" \
        --seed "$HUMAN_AUDIT_SEED" \
        --out "$REPORT_DIR/human_audit.csv" \
        --key-file "$REPORT_DIR/human_audit.key.json" \
        --env-file "$ENV_FILE"
}

run_score_audit() {
    mkdir -p "$REPORT_DIR"
    uv run evaluation-ddi-rag score-human-audit \
        --csv "$REPORT_DIR/human_audit.csv" \
        --key-file "$REPORT_DIR/human_audit.key.json" \
        --judge-checkpoint "$JUDGE_FILE" \
        --out "$REPORT_DIR/human_audit_agreement.json"
}

ACTION="${1:-status}"
case "$ACTION" in
    status)                 show_status ;;
    preflight|dry-run)      run_preflight ;;
    judge)                  run_judge && show_status ;;
    report)                 run_report && show_status ;;
    export-audit)           run_export_audit && show_status ;;
    score-audit)            run_score_audit && show_status ;;
    all|continue)
        run_preflight
        run_judge
        run_report
        run_export_audit
        show_status
        ;;
    *)
        echo "Usage: $0 {status|preflight|dry-run|judge|report|export-audit|score-audit|all}" >&2
        exit 1
        ;;
esac
