SUBMODULE_URL=git@github.com:dhanarkusuma/ddi-qa-dataset.git
SUBMODULE_PATH=datasets
SUBMODULE_BRANCH=main

.PHONY: help add-submodule submodule-sync submodule-update submodule-status submodule-remove \
        infra-up infra-down infra-logs test \
        predict-status predict predict-verify eval-deterministic \
        judge-status judge-dry-run judge eval-final audit-export audit-score

help:
	@echo "Available commands:"
	@echo "  make infra-up            - Start Milvus infrastructure containers"
	@echo "  make infra-down          - Stop infrastructure containers"
	@echo "  make infra-logs          - View infrastructure container logs"
	@echo "  make test                - Run pytest suite"
	@echo ""
	@echo "Split Evaluation Pipeline Commands (Prediction vs. Blind LLM Judge):"
	@echo "  make predict-status      - Show retrieval & QA generation checkpoint status"
	@echo "  make predict             - Run full prediction pipeline (retrieval + generation + verify)"
	@echo "  make predict-verify      - Validate prediction completeness & emit prediction_manifest.json"
	@echo '  make eval-deterministic  - Run $$0 deterministic Layer 1-2 preview report'
	@echo "  make judge-status        - Show Blind LLM Judge & Human Audit status (Zero Docker)"
	@echo "  make judge-dry-run       - Run preflight hash validation & Judge token estimate (0 API calls)"
	@echo "  make judge               - Execute isolated Blind LLM-as-a-Judge auditing"
	@echo "  make eval-final          - Assemble final comparative report offline with Judge results"
	@echo "  make audit-export        - Export 50-sample blinded human_audit.csv"
	@echo "  make audit-score         - Score completed human_audit.csv against Judge (Cohen's kappa)"
	@echo ""
	@echo "Dataset & Git Submodule Commands:"
	@echo "  make add-submodule"
	@echo "  make submodule-update"
	@echo "  make submodule-sync"
	@echo "  make submodule-status"
	@echo "  make submodule-remove MODULE_PATH=<path>"
	@echo ""

infra-up:
	docker compose --profile ui up -d

infra-down:
	docker compose down

infra-logs:
	docker compose logs -f

test:
	uv run pytest -v

predict-status:
	./scripts/run_predict.sh status

predict:
	./scripts/run_predict.sh all

predict-verify:
	./scripts/run_predict.sh verify

eval-deterministic:
	./scripts/run_predict.sh preview-eval

judge-status:
	./scripts/run_judge.sh status

judge-dry-run:
	./scripts/run_judge.sh preflight

judge:
	./scripts/run_judge.sh judge

eval-final:
	./scripts/run_judge.sh report

audit-export:
	./scripts/run_judge.sh export-audit

audit-score:
	./scripts/run_judge.sh score-audit

# Add a new submodule
add-submodule:
	git submodule add -b "$(SUBMODULE_BRANCH)" "$(SUBMODULE_URL)" "$(SUBMODULE_PATH)"
	git submodule update

# Synchronize submodule URLs with .gitmodules
submodule-sync:
	git submodule sync

submodule-update:
	git submodule update --remote --merge

# Show submodule status
submodule-status:
	git submodule status

# Remove a submodule
submodule-remove:
	@test -n "$(MODULE_PATH)" || (echo "ERROR: MODULE_PATH is required"; exit 1)
	git rm "$(MODULE_PATH)"
	@echo "Submodule removed. Don't forget to commit the changes."
