#!/usr/bin/env bash
# Prediction Stage Orchestrator for evaluation-ddi-rag
# Exclusively handles Native Retrieval (Stages 1-3), Controlled Shared Generation (Stage 4),
# Prediction Integrity Verification (prediction_manifest.json), and Optional $0 Deterministic Preview.
# Does NOT invoke Blind LLM-as-a-Judge (see scripts/run_judge.sh).
#
# Usage:
#   ./scripts/run_predict.sh status                # Show dynamic checkpoint progress per arm
#   ./scripts/run_predict.sh retrieve-hybrid-5-3   # Retrieval: hybrid_k2_5_3 (Milvus only)
#   ./scripts/run_predict.sh retrieve-hybrid-8-6   # Retrieval: hybrid_k2_8_6 (Milvus only)
#   ./scripts/run_predict.sh retrieve-kg           # Retrieval: kg_ddi        (Neo4j only)
#   ./scripts/run_predict.sh retrieve-all          # Run retrieval for all configured RAG arms
#   ./scripts/run_predict.sh generate              # Run SharedLLMGenerator across all configured arms
#   ./scripts/run_predict.sh generate-hybrid-5-3   # Generate single arm: hybrid_k2_5_3
#   ./scripts/run_predict.sh generate-hybrid-8-6   # Generate single arm: hybrid_k2_8_6
#   ./scripts/run_predict.sh generate-kg           # Generate single arm: kg_ddi
#   ./scripts/run_predict.sh generate-no-rag       # Generate control arm: no_rag
#   ./scripts/run_predict.sh verify                # Validate predictions & write prediction_manifest.json
#   ./scripts/run_predict.sh preview-eval          # Zero-cost ($0) deterministic Layer 1-2 report
#   ./scripts/run_predict.sh all                   # Resume end-to-end prediction pipeline

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

BENCHMARK="${BENCHMARK:-qa_benchmark.jsonl}"
ENV_FILE="${ENV_FILE:-.env}"
OUT_DIR="${OUT_DIR:-outputs}"
REPORT_DIR="${REPORT_DIR:-reports}"
SYSTEMS="${SYSTEMS:-hybrid_k2_5_3 hybrid_k2_8_6 kg_ddi no_rag}"
GEN_WORKERS="${GEN_WORKERS:-6}"
GEN_PROVIDER="${GEN_PROVIDER:-}"
GEN_MODEL="${GEN_MODEL:-}"
GEN_SEED="${GEN_SEED:-}"
ADAPTER_MODE_OVERRIDE="${ADAPTER_MODE_OVERRIDE:-jsonl}"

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

count_missing_ids() {
    local bench_file="$1"
    local target_file="$2"
    "${PY_CMD[@]}" - "$bench_file" "$target_file" <<'PY'
import json, pathlib, sys
bp = pathlib.Path(sys.argv[1])
tp = pathlib.Path(sys.argv[2])
if not bp.is_file():
    print(-1)
    raise SystemExit(0)

def read_ids(p: pathlib.Path) -> set[str]:
    if not p.is_file():
        return set()
    out: set[str] = set()
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                qid = obj.get("query_id") if isinstance(obj, dict) else None
                if qid:
                    out.add(str(qid))
            except Exception:
                continue
    return out

bench_ids = read_ids(bp)
target_ids = read_ids(tp)
print(len(bench_ids - target_ids))
PY
}

ensure_milvus() {
    echo "[INFO] Verifying Milvus (9091) container for Hybrid DDI-RAG..."
    docker compose -f ../ddi-rag/docker-compose.yml up -d etcd minio milvus-standalone
    for _ in $(seq 1 45); do
        local mil_ok
        mil_ok="$(curl -s -o /dev/null -w "%{http_code}" http://localhost:9091/healthz || true)"
        if [[ "$mil_ok" == "200" ]]; then
            return 0
        fi
        sleep 2
    done
    echo "[ERROR] Timed out waiting for Milvus healthcheck (http://localhost:9091/healthz)." >&2
    exit 1
}

ensure_neo4j() {
    echo "[INFO] Verifying Neo4j (7474) container for KG-DDI-QA..."
    docker compose -f ../kg-ddi-qa/docker-compose.yml up -d
    for _ in $(seq 1 45); do
        local neo_ok
        neo_ok="$(curl -s -o /dev/null -w "%{http_code}" http://localhost:7474 || true)"
        if [[ "$neo_ok" == "200" ]]; then
            return 0
        fi
        sleep 2
    done
    echo "[ERROR] Timed out waiting for Neo4j healthcheck (http://localhost:7474)." >&2
    exit 1
}

require_benchmark() {
    if [[ ! -f "$BENCHMARK" ]]; then
        echo "[ERROR] Benchmark file not found: $BENCHMARK" >&2
        echo "        Run: uv run evaluation-ddi-rag build-qa-benchmark --out $BENCHMARK" >&2
        exit 1
    fi
}

require_retrieval_complete() {
    local sys_name="$1"
    local cache_file="$OUT_DIR/retrieved_${sys_name}.jsonl"
    if [[ "$ADAPTER_MODE_OVERRIDE" != "jsonl" ]]; then
        return 0
    fi
    require_benchmark
    local missing
    missing="$(count_missing_ids "$BENCHMARK" "$cache_file")"
    if [[ "$missing" -ne 0 ]]; then
        echo "[ERROR] Preflight failed for '$sys_name': retrieval cache '$cache_file' is missing $missing benchmark query_ids." >&2
        echo "        Complete retrieval stage first before invoking SharedLLMGenerator." >&2
        exit 1
    fi
}

build_system_mappings() {
    local mappings=()
    local sys
    for sys in $SYSTEMS; do
        mappings+=("${sys}=${OUT_DIR}/qa_${sys}.jsonl")
    done
    printf '%s\n' "${mappings[@]}"
}

show_status() {
    local target_n
    target_n="$(count_unique_ids "$BENCHMARK")"
    echo "======================================================================"
    echo " Prediction Stage Checkpoint Status (Benchmark: $BENCHMARK, N=$target_n)"
    echo " Output Dir: $OUT_DIR | Systems: $SYSTEMS"
    echo "======================================================================"
    printf "  %-44s : %s\n" "Benchmark ($BENCHMARK)" "$target_n unique queries"
    local sys
    for sys in $SYSTEMS; do
        if [[ "$sys" != "no_rag" ]]; then
            local ret_f="$OUT_DIR/retrieved_${sys}.jsonl"
            printf "  %-44s : %s / %s\n" "Retrieval [$sys]" "$(count_unique_ids "$ret_f")" "$target_n"
        fi
    done
    for sys in $SYSTEMS; do
        local qa_f="$OUT_DIR/qa_${sys}.jsonl"
        printf "  %-44s : %s / %s\n" "QA Generation [$sys]" "$(count_unique_ids "$qa_f")" "$target_n"
    done
    if [[ -f "$OUT_DIR/prediction_manifest.json" ]]; then
        printf "  %-44s : READY (%s/prediction_manifest.json)\n" "Prediction Manifest" "$OUT_DIR"
    else
        printf "  %-44s : PENDING\n" "Prediction Manifest"
    fi
    if [[ -f "$REPORT_DIR/comparative_report_deterministic.json" ]]; then
        printf "  %-44s : READY (%s/comparative_report_deterministic.md)\n" 'Deterministic Preview Report ($0)' "$REPORT_DIR"
    else
        printf "  %-44s : PENDING\n" 'Deterministic Preview Report ($0)'
    fi
    echo "----------------------------------------------------------------------"
}

run_retrieve_arm() {
    local sys_name="$1"
    require_benchmark
    mkdir -p "$OUT_DIR"
    case "$sys_name" in
        hybrid_k2_5_3|hybrid_k2_8_6)
            ensure_milvus
            ;;
        kg_ddi)
            ensure_neo4j
            ;;
        *)
            echo "[ERROR] Unsupported retrieval arm: $sys_name" >&2
            exit 1
            ;;
    esac
    uv run evaluation-ddi-rag retrieve-qa \
        --system "$sys_name" \
        --benchmark "$BENCHMARK" \
        --out "$OUT_DIR/retrieved_${sys_name}.jsonl" \
        --env-file "$ENV_FILE"
}

run_retrieve_all() {
    require_benchmark
    local sys
    for sys in $SYSTEMS; do
        if [[ "$sys" == "no_rag" ]]; then
            continue
        fi
        local ret_f="$OUT_DIR/retrieved_${sys}.jsonl"
        local missing
        missing="$(count_missing_ids "$BENCHMARK" "$ret_f")"
        if [[ "$missing" -gt 0 ]]; then
            run_retrieve_arm "$sys"
        else
            echo "[INFO] Retrieval cache for '$sys' already covers 100% of benchmark queries ($ret_f)."
        fi
    done
}

run_generate_arm() {
    local sys_name="$1"
    require_benchmark
    mkdir -p "$OUT_DIR"

    local cmd=(
        uv run evaluation-ddi-rag run-qa
        --system "$sys_name"
        --benchmark "$BENCHMARK"
        --out "$OUT_DIR/qa_${sys_name}.jsonl"
        --workers "$GEN_WORKERS"
        --env-file "$ENV_FILE"
    )

    if [[ "$sys_name" != "no_rag" ]]; then
        require_retrieval_complete "$sys_name"
        if [[ -n "$ADAPTER_MODE_OVERRIDE" ]]; then
            cmd+=(--mode "$ADAPTER_MODE_OVERRIDE")
        fi
        if [[ "$ADAPTER_MODE_OVERRIDE" == "jsonl" ]]; then
            cmd+=(--cache-path "$OUT_DIR/retrieved_${sys_name}.jsonl")
        fi
    fi

    if [[ -n "$GEN_PROVIDER" ]]; then
        cmd+=(--provider "$GEN_PROVIDER")
    fi
    if [[ -n "$GEN_MODEL" ]]; then
        cmd+=(--model "$GEN_MODEL")
    fi
    if [[ -n "$GEN_SEED" ]]; then
        cmd+=(--seed "$GEN_SEED")
    fi

    "${cmd[@]}"
}

run_generate_all() {
    local sys
    for sys in $SYSTEMS; do
        run_generate_arm "$sys"
    done
}

run_verify() {
    require_benchmark
    local sys_args=()
    while IFS= read -r line; do
        [[ -n "$line" ]] && sys_args+=("$line")
    done < <(build_system_mappings)

    uv run evaluation-ddi-rag verify-predictions \
        --benchmark "$BENCHMARK" \
        --systems "${sys_args[@]}" \
        --manifest-out "$OUT_DIR/prediction_manifest.json"
}

run_preview_eval() {
    require_benchmark
    mkdir -p "$REPORT_DIR"
    local sys_args=()
    while IFS= read -r line; do
        [[ -n "$line" ]] && sys_args+=("$line")
    done < <(build_system_mappings)

    uv run evaluation-ddi-rag evaluate-qa \
        --benchmark "$BENCHMARK" \
        --systems "${sys_args[@]}" \
        --out "$REPORT_DIR/comparative_report_deterministic.json" \
        --env-file "$ENV_FILE"
}

ACTION="${1:-status}"
case "$ACTION" in
    status)                        show_status ;;
    retrieve-hybrid-5-3|stage1)    run_retrieve_arm "hybrid_k2_5_3" && show_status ;;
    retrieve-hybrid-8-6|stage2)    run_retrieve_arm "hybrid_k2_8_6" && show_status ;;
    retrieve-kg|stage3)            run_retrieve_arm "kg_ddi" && show_status ;;
    retrieve-all)                  run_retrieve_all && show_status ;;
    generate-hybrid-5-3|stage4a)   run_generate_arm "hybrid_k2_5_3" && show_status ;;
    generate-hybrid-8-6|stage4b)   run_generate_arm "hybrid_k2_8_6" && show_status ;;
    generate-kg|stage4c)           run_generate_arm "kg_ddi" && show_status ;;
    generate-no-rag|stage4d)       run_generate_arm "no_rag" && show_status ;;
    generate|stage4)               run_generate_all && show_status ;;
    verify)                        run_verify && show_status ;;
    preview-eval)                  run_preview_eval && show_status ;;
    all|continue)
        run_retrieve_all
        run_generate_all
        run_verify
        run_preview_eval
        show_status
        ;;
    *)
        echo "Usage: $0 {status|retrieve-hybrid-5-3|retrieve-hybrid-8-6|retrieve-kg|retrieve-all|generate|generate-hybrid-5-3|generate-hybrid-8-6|generate-kg|generate-no-rag|verify|preview-eval|all}" >&2
        exit 1
        ;;
esac
