#!/usr/bin/env bash
# Resumable, stage-by-stage Phase S5 Benchmark Runner for evaluation-ddi-rag v0.2.0
# Every stage uses idempotent append-only JSONL checkpoints keyed by query_id,
# so stopping or resuming at any point skips all previously completed queries.
#
# Usage:
#   ./scripts/run_phase_s5.sh status     # Show current JSONL checkpoint progress
#   ./scripts/run_phase_s5.sh stage1     # Stage 1: Batch retrieval - hybrid_k2_5_3 (600 queries)
#   ./scripts/run_phase_s5.sh stage2     # Stage 2: Batch retrieval - hybrid_k2_8_6 (600 queries)
#   ./scripts/run_phase_s5.sh stage3     # Stage 3: Batch retrieval - kg_ddi        (600 queries)
#   ./scripts/run_phase_s5.sh stage4     # Stage 4: Controlled QA generation across all 4 arms (600 x 4)
#   ./scripts/run_phase_s5.sh stage5     # Stage 5: Scoring, Stats & Blind Judge (evaluate-qa --with-judge)
#   ./scripts/run_phase_s5.sh stage6     # Stage 6: Export 50-sample blinded human_audit.csv
#   ./scripts/run_phase_s5.sh continue   # Resume from the first incomplete stage and run through stage6

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

BENCHMARK="${BENCHMARK:-qa_benchmark.jsonl}"
GEN_WORKERS="${GEN_WORKERS:-6}"
JUDGE_WORKERS="${JUDGE_WORKERS:-4}"

count_lines() {
    local f="$1"
    if [[ -f "$f" ]]; then
        wc -l < "$f" | tr -d ' '
    else
        echo "0"
    fi
}

ensure_services() {
    echo "[INFO] Verifying Neo4j (7474) and Milvus (9091) Docker containers..."
    docker compose -f ../kg-ddi-qa/docker-compose.yml up -d
    docker compose -f ../ddi-rag/docker-compose.yml up -d etcd minio milvus-standalone
    for _ in $(seq 1 45); do
        local neo_ok mil_ok
        neo_ok="$(curl -s -o /dev/null -w "%{http_code}" http://localhost:7474 || true)"
        mil_ok="$(curl -s -o /dev/null -w "%{http_code}" http://localhost:9091/healthz || true)"
        if [[ "$neo_ok" == "200" && "$mil_ok" == "200" ]]; then
            return 0
        fi
        sleep 2
    done
    echo "[ERROR] Timed out waiting for Neo4j or Milvus healthchecks." >&2
    exit 1
}

show_status() {
    echo "================================================================"
    echo " Phase S5 Benchmark Checkpoint Status (Target: 600 queries/arm)"
    echo "================================================================"
    printf "  %-42s : %s / 600\n" "Benchmark (qa_benchmark.jsonl)" "$(count_lines "$BENCHMARK")"
    printf "  %-42s : %s / 600\n" "Stage 1 - Retrieval hybrid_k2_5_3" "$(count_lines outputs/retrieved_hybrid_k2_5_3.jsonl)"
    printf "  %-42s : %s / 600\n" "Stage 2 - Retrieval hybrid_k2_8_6" "$(count_lines outputs/retrieved_hybrid_k2_8_6.jsonl)"
    printf "  %-42s : %s / 600\n" "Stage 3 - Retrieval kg_ddi" "$(count_lines outputs/retrieved_kg_ddi.jsonl)"
    printf "  %-42s : %s / 600\n" "Stage 4a - QA Gen hybrid_k2_5_3" "$(count_lines outputs/qa_hybrid_k2_5_3.jsonl)"
    printf "  %-42s : %s / 600\n" "Stage 4b - QA Gen hybrid_k2_8_6" "$(count_lines outputs/qa_hybrid_k2_8_6.jsonl)"
    printf "  %-42s : %s / 600\n" "Stage 4c - QA Gen kg_ddi" "$(count_lines outputs/qa_kg_ddi.jsonl)"
    printf "  %-42s : %s / 600\n" "Stage 4d - QA Gen no_rag" "$(count_lines outputs/qa_no_rag.jsonl)"
    printf "  %-42s : %s / 2400\n" "Stage 5 - Blind Judge (judge_eval.jsonl)" "$(count_lines outputs/judge_eval.jsonl)"
    if [[ -f reports/comparative_report.json ]]; then
        printf "  %-42s : READY (reports/comparative_report.md)\n" "Comparative Report"
    else
        printf "  %-42s : PENDING\n" "Comparative Report"
    fi
    if [[ -f reports/human_audit.csv ]]; then
        printf "  %-42s : READY (%s rows incl. header)\n" "Stage 6 - Blinded Human Audit CSV" "$(count_lines reports/human_audit.csv)"
    else
        printf "  %-42s : PENDING\n" "Stage 6 - Blinded Human Audit CSV"
    fi
    echo "----------------------------------------------------------------"
}

run_stage1() {
    ensure_services
    uv run evaluation-ddi-rag retrieve-qa \
        --system hybrid_k2_5_3 \
        --benchmark "$BENCHMARK" \
        --out outputs/retrieved_hybrid_k2_5_3.jsonl
}

run_stage2() {
    ensure_services
    uv run evaluation-ddi-rag retrieve-qa \
        --system hybrid_k2_8_6 \
        --benchmark "$BENCHMARK" \
        --out outputs/retrieved_hybrid_k2_8_6.jsonl
}

run_stage3() {
    ensure_services
    uv run evaluation-ddi-rag retrieve-qa \
        --system kg_ddi \
        --benchmark "$BENCHMARK" \
        --out outputs/retrieved_kg_ddi.jsonl
}

run_stage4() {
    uv run evaluation-ddi-rag run-qa --system hybrid_k2_5_3 --benchmark "$BENCHMARK" --out outputs/qa_hybrid_k2_5_3.jsonl --workers "$GEN_WORKERS"
    uv run evaluation-ddi-rag run-qa --system hybrid_k2_8_6 --benchmark "$BENCHMARK" --out outputs/qa_hybrid_k2_8_6.jsonl --workers "$GEN_WORKERS"
    uv run evaluation-ddi-rag run-qa --system kg_ddi        --benchmark "$BENCHMARK" --out outputs/qa_kg_ddi.jsonl        --workers "$GEN_WORKERS"
    uv run evaluation-ddi-rag run-qa --system no_rag        --benchmark "$BENCHMARK" --out outputs/qa_no_rag.jsonl        --workers "$GEN_WORKERS"
}

run_stage5() {
    uv run evaluation-ddi-rag evaluate-qa \
        --benchmark "$BENCHMARK" \
        --systems hybrid_k2_5_3=outputs/qa_hybrid_k2_5_3.jsonl \
                  hybrid_k2_8_6=outputs/qa_hybrid_k2_8_6.jsonl \
                  kg_ddi=outputs/qa_kg_ddi.jsonl \
                  no_rag=outputs/qa_no_rag.jsonl \
        --with-judge \
        --judge-checkpoint outputs/judge_eval.jsonl \
        --workers "$JUDGE_WORKERS" \
        --out reports/comparative_report.json
}

run_stage6() {
    uv run evaluation-ddi-rag export-human-audit \
        --benchmark "$BENCHMARK" \
        --systems hybrid_k2_5_3=outputs/qa_hybrid_k2_5_3.jsonl \
                  hybrid_k2_8_6=outputs/qa_hybrid_k2_8_6.jsonl \
                  kg_ddi=outputs/qa_kg_ddi.jsonl \
        --n 50 \
        --seed 42 \
        --out reports/human_audit.csv \
        --key-file reports/human_audit.key.json
}

ACTION="${1:-status}"
case "$ACTION" in
    status)   show_status ;;
    stage1)   run_stage1 && show_status ;;
    stage2)   run_stage2 && show_status ;;
    stage3)   run_stage3 && show_status ;;
    stage4)   run_stage4 && show_status ;;
    stage5)   run_stage5 && show_status ;;
    stage6)   run_stage6 && show_status ;;
    continue|all)
        [[ "$(count_lines outputs/retrieved_hybrid_k2_5_3.jsonl)" -lt 600 ]] && run_stage1
        [[ "$(count_lines outputs/retrieved_hybrid_k2_8_6.jsonl)" -lt 600 ]] && run_stage2
        [[ "$(count_lines outputs/retrieved_kg_ddi.jsonl)" -lt 600 ]] && run_stage3
        run_stage4
        run_stage5
        run_stage6
        show_status
        ;;
    *)
        echo "Usage: $0 {status|stage1|stage2|stage3|stage4|stage5|stage6|continue}" >&2
        exit 1
        ;;
esac
