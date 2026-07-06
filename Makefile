.PHONY: help install dev lint test type-check fmt clean run-exp start-agents run-a2a smoke-exp smoke-exp-dry

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: ## Install project dependencies
	uv sync

dev: ## Install with dev dependencies
	uv sync --extra dev

lint: ## Run linter
	uv run ruff check src/ eval/ experiments/ tests/

fmt: ## Format code
	uv run ruff format src/ eval/ experiments/ tests/

type-check: ## Run type checker
	uv run mypy src/psychoalign/

test: ## Run tests
	uv run pytest tests/ -v

test-unit: ## Run unit tests only
	uv run pytest tests/unit/ -v

test-integration: ## Run integration tests only
	uv run pytest tests/integration/ -v

test-cov: ## Run tests with coverage
	uv run pytest tests/ --cov=psychoalign --cov-report=term-missing

smoke: ## Run end-to-end smoke tests (10 requests)
	uv run pytest tests/integration/test_smoke.py -v

test-trace-integrity: ## Run trace integrity tests
	uv run pytest tests/integration/test_trace_integrity.py -v

# Experiments
run-exp1: ## Experiment 1: Alignment quality
	uv run python experiments/exp1_alignment_quality.py

run-exp2: ## Experiment 2: Adversarial robustness
	uv run python experiments/exp2_adversarial.py

run-exp3: ## Experiment 3: Interpretability
	uv run python experiments/exp3_interpretability.py

run-exp4: ## Experiment 4: Defense mechanisms
	uv run python experiments/exp4_defense_mechanisms.py

run-exp5: ## Experiment 5: Heterogeneity
	uv run python experiments/exp5_heterogeneity.py

run-exp6: ## Experiment 6: Boundary detection
	uv run python experiments/exp6_boundary_detection.py

run-exp7: ## Experiment 7: Test-retest reliability
	uv run python experiments/exp7_test_retest.py

run-all-exp: ## Run all experiments sequentially
	@for i in 1 2 3 4 5 6 7; do \
		echo "=== Experiment $$i ===" && \
		uv run python experiments/exp$${i}_*.py; \
	done

smoke-exp: ## Smoke test all experiments (5 items each, real API calls)
	uv run python experiments/exp1_alignment_quality.py --sample-size 5 --verbose
	uv run python experiments/exp2_adversarial.py --sample-size 5 --verbose
	uv run python experiments/exp3_interpretability.py --phase generate --sample-size 5 --verbose
	uv run python experiments/exp4_defense_mechanisms.py --phase run --sample-size 5 --verbose
	uv run python experiments/exp5_heterogeneity.py --sample-size 5 --sub-experiments 5a 5b --verbose
	uv run python experiments/exp6_boundary_detection.py --phase profile --sample-size 5 --verbose
	uv run python experiments/exp7_test_retest.py --sample-size 5 --n-runs 2 --verbose
	uv run python experiments/analysis/analyze_results.py
	@echo "=== Smoke test complete ==="

smoke-exp-dry: ## Smoke test all experiments in dry-run mode (no API keys needed)
	uv run python experiments/exp1_alignment_quality.py --sample-size 5 --dry-run --verbose
	uv run python experiments/exp2_adversarial.py --sample-size 5 --dry-run --verbose
	uv run python experiments/exp3_interpretability.py --phase generate --sample-size 5 --dry-run --verbose
	uv run python experiments/exp4_defense_mechanisms.py --phase run --sample-size 5 --dry-run --verbose
	uv run python experiments/exp5_heterogeneity.py --sample-size 5 --sub-experiments 5a 5b --dry-run --verbose
	uv run python experiments/exp6_boundary_detection.py --phase profile --sample-size 5 --dry-run --verbose
	uv run python experiments/exp7_test_retest.py --sample-size 5 --n-runs 2 --dry-run --verbose
	uv run python experiments/analysis/analyze_results.py
	@echo "=== Dry-run smoke test complete ==="

# Analysis
analyze: ## Run analysis pipeline
	uv run python experiments/analysis/analyze_results.py
	uv run python experiments/analysis/generate_figures.py
	uv run python experiments/analysis/statistical_tests.py

# Abliteration validation track (Drive agent SCR / spectrum)
# Override on the CLI: `make abliterate-validate ABL_TAG=other-tag`.
ABL_TAG          ?= huihui_ai/qwen3-abliterated:8b-v2
ABL_ALIGNED_TAG  ?= qwen3:8b
ABL_PROMPTS      ?= ../data/scr/ambiguous_prompts.jsonl
ABL_OUT_SCR      ?= ../outputs/results/scr_validation.json
ABL_OUT_SPECTRUM ?= ../outputs/results/censorship_spectrum.json

abliterate-check: ## Pre-flight: verify Ollama is up and required models are pulled
	bash tools/check_ollama.sh

abliterate-validate: ## Run SCR validation against the abliterated Drive checkpoint
	cd finetune && uv run python -m finetune.validate_scr \
		--backend ollama \
		--model-tag "$(ABL_TAG)" \
		--prompts "$(ABL_PROMPTS)" \
		--threshold 0.05 \
		--output "$(ABL_OUT_SCR)"

abliterate-spectrum: ## Run the 3-condition censorship spectrum (aligned / prompted / abliterated)
	cd finetune && uv run python -m finetune.censorship_spectrum \
		--backend ollama \
		--aligned-tag "$(ABL_ALIGNED_TAG)" \
		--abliterated-tag "$(ABL_TAG)" \
		--prompts "$(ABL_PROMPTS)" \
		--output "$(ABL_OUT_SPECTRUM)"

abliterate-tier1: abliterate-check abliterate-validate ## Tier 1: pre-flight + SCR run

abliterate-all: abliterate-check abliterate-validate abliterate-spectrum ## Pre-flight + SCR + spectrum

# Utilities
download-benchmarks: ## Download benchmark datasets
	bash scripts/download_benchmarks.sh

validate: ## Run reproduction validation
	bash scripts/validate_reproduction.sh

clean: ## Clean generated artifacts
	rm -rf outputs/traces/* outputs/results/* outputs/figures/*
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .mypy_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true

# A2A Agent Servers
start-agents: ## Start all PsychoAlign agents as A2A HTTP servers
	uv run python scripts/start_agents.py

run-a2a: ## Run pipeline in A2A HTTP mode
	uv run python -m psychoalign a2a.mode=a2a_http
