SUBMODULE_URL=git@github.com:dhanarkusuma/ddi-qa-dataset.git
SUBMODULE_PATH=datasets
SUBMODULE_BRANCH=main

.PHONY: help add-submodule submodule-sync submodule-update submodule-status submodule-remove infra-up infra-down infra-logs test

help:
	@echo "Available commands:"
	@echo "  make infra-up          - Start Milvus infrastructure containers"
	@echo "  make infra-down        - Stop infrastructure containers"
	@echo "  make infra-logs        - View infrastructure container logs"
	@echo "  make test              - Run pytest suite"
	@echo ""
	@echo "Dataset & Git Submodule Commands:"
	@echo "  make init-dataset"
	@echo "  make update-dataset"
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
