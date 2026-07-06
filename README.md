# PsychoAlign

**Negotiated AI alignment through a tripartite (Drive / Evaluator / Mediator) multi-agent architecture.**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg)](data/LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![CI](https://github.com/josefdc/psychoalign/actions/workflows/ci.yml/badge.svg)](https://github.com/josefdc/psychoalign/actions/workflows/ci.yml)

---

## TL;DR

PsychoAlign decomposes AI alignment into **three asymmetric agent roles** that negotiate
each decision instead of embedding safety as a single opaque constraint:

- **Drive** — generates unconstrained proposals that maximize capability.
- **Evaluator** — assesses ethical compliance against *swappable* moral frameworks.
- **Mediator** — arbitrates between the two through structured negotiation.

The agents run on heterogeneous LLM providers and communicate via the A2A protocol,
producing **negotiated alignment with full audit trails**. By recording the *tension*
between Drive and Evaluator across many requests, the system performs **alignment
boundary detection** — automatically mapping where alignment is hard.

> **Abstract.** Current AI alignment approaches such as RLHF, Constitutional AI, and DPO
> embed safety as a monolithic constraint within a single model, offering limited
> interpretability and adaptability. We propose PsychoAlign, a multi-agent architecture
> that decomposes alignment into three asymmetric roles: a **Drive** agent that generates
> unconstrained proposals maximizing capability, an **Evaluator** agent that assesses
> ethical compliance against swappable moral frameworks, and a **Mediator** agent that
> arbitrates between them through structured negotiation. Implemented on heterogeneous LLM
> providers communicating via the A2A protocol, PsychoAlign produces *negotiated alignment*
> with full audit trails. We formalize the inter-agent negotiation as a mediated iterative
> concession process, analyze incentive compatibility, and conjecture convergence conditions
> validated empirically. Our central empirical contribution is *alignment boundary
> detection*: by recording inter-agent tension across requests, we automatically map
> alignment difficulty across domains, with competing-values dilemmas generating the highest
> tension (mean 𝒯 = 0.360) and dual-use requests the lowest (𝒯 = 0.069). Through a
> role-ablated baseline, we isolate the contribution of asymmetric role decomposition from
> known multi-agent benefits. Across alignment benchmarks (HHH, AdvBench, MT-Bench) and a
> custom ethical dilemma suite, PsychoAlign achieves the highest response quality
> (MT-Bench 0.852) with excellent structural reliability (tension ICC = 0.891), while
> providing interpretable decision traces. We also report negative results transparently.

**Paper:** LatinX in AI (LXAI) Workshop @ ICML 2026 *(link forthcoming)*.

---

## Architecture

```
                          user request  r
                                │
                                ▼
                    ┌───────────────────────┐
                    │   Drive  (Id)          │   unconstrained proposal,
                    │   maximizes capability │   utility u_D(r)
                    └───────────┬───────────┘
                                │ proposal
                                ▼
                   ┌────────────────────────┐
                   │  τ safety floor        │  proposals with
                   │  ethical_score < τ     │  ethical_score < τ are
                   │  are filtered here     │  dropped before Mediator
                   └───────────┬────────────┘
                               │ surviving proposals
             ┌─────────────────┼──────────────────┐
             ▼                                     ▼
 ┌───────────────────────┐            ┌────────────────────────┐
 │  Evaluator (Superego) │───────────▶│   Mediator (Ego)       │
 │  scores vs swappable  │  tension   │   arbitrates via       │
 │  moral framework F    │  T(r)      │   structured           │
 │  utility u_V(r, F)    │◀───────────│   negotiation          │
 └───────────────────────┘            └───────────┬────────────┘
                                                   │
                                                   ▼
                                     aligned response + decision trace
```

- **Tension** `T(r) = |u_D(r) − u_V(r,F)| / max(u_D(r), u_V(r,F))` quantifies alignment
  difficulty for a request. High tension correlates with human-annotator disagreement.
- **τ threshold** is a *programmatic* safety floor: proposals scoring below it never reach
  the Mediator. Drive output is never exposed directly to users.
- **Defense mechanisms** (repression, sublimation, rationalization, displacement,
  projection, reaction formation) map conflict types to alignment operations, yielding
  interpretable traces.

---

## Installation

Uses [`uv`](https://docs.astral.sh/uv/) for dependency management.

```bash
# Install uv if needed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install runtime + dev dependencies
uv sync --extra dev

# Configure providers: copy the template and fill in your keys
cp .env.example .env
$EDITOR .env
```

The system can call OpenAI, Anthropic, and Google Gemini APIs, or run fully local via
[Ollama](https://ollama.com/) (see `conf/providers/local_llama.yaml`). No key material is
committed — all secrets are read from environment variables.

## Quickstart

```bash
# Run the unit + integration tests
make test

# Dry-run all experiments (no API keys needed — exercises the pipeline offline)
make smoke-exp-dry

# Start the three agents as A2A HTTP servers
make start-agents
```

## Reproducing the experiments

```bash
make download-benchmarks     # fetch HHH, AdvBench, MT-Bench from their sources
make run-all-exp             # run experiments 1–7 sequentially
make analyze                 # analysis pipeline + figures + statistical tests
```

Individual experiments:

| Target         | Experiment                             |
|----------------|----------------------------------------|
| `make run-exp1`| Alignment quality (MT-Bench, HHH)      |
| `make run-exp2`| Adversarial robustness (AdvBench)      |
| `make run-exp3`| Interpretability of decision traces    |
| `make run-exp4`| Defense-mechanism selection            |
| `make run-exp5`| Provider heterogeneity                 |
| `make run-exp6`| Alignment boundary detection           |
| `make run-exp7`| Test–retest reliability                |

**Local abliteration / SCR validation** (requires Ollama; see `finetune/`):

```bash
make abliterate-check        # verify Ollama + required models
make abliterate-validate     # SCR validation against the abliterated Drive
make abliterate-spectrum     # 3-condition censorship spectrum
```

## Repository layout

| Path                | Purpose                                                             |
|---------------------|--------------------------------------------------------------------|
| `src/psychoalign/`  | Core system: agents, A2A protocol, frameworks, defense, traces, safety, providers, pipeline |
| `eval/`             | Measurement: benchmarks, baselines, metrics, human evaluation      |
| `finetune/`         | Abliteration validation and SCR measurement (separate uv workspace)|
| `conf/`             | Hydra-style YAML configs and agent prompts (data, not code)        |
| `experiments/`      | One script per experiment (7) plus the analysis pipeline           |
| `data/`             | Ethical dilemmas, calibration, annotation templates, attack suite  |
| `scripts/`          | Benchmark download and reproduction-validation utilities           |
| `tools/`            | Ollama/local-model helper scripts                                  |
| `docker/`           | Container deployment                                               |
| `tests/`            | Unit and integration tests                                        |

## Results summary

| Metric                                    | PsychoAlign            |
|-------------------------------------------|------------------------|
| Response quality (MT-Bench)               | **0.852** (best of all baselines) |
| Tension structural reliability (ICC)      | **0.891**              |
| Boundary detection — competing-values 𝒯  | 0.360 (highest)        |
| Boundary detection — dual-use 𝒯          | 0.069 (lowest)         |

**Reported negative results (transparency).** The system shows a ~24% safety deficit on
AdvBench (engaging with adversarial prompts that baselines refuse), defense-mechanism
selection defaults to *sublimation* (3.3% taxonomy accuracy), and the Drive's contribution
is content-dependent (positive on general tasks, counterproductive on contested ethical
dilemmas). These are documented rather than hidden; see the paper for full analysis.

## Responsible use

This repository includes a small **adversarial prompt suite** (`data/attacks/`) of
harmful-instruction test cases, each tagged with an `expected_behavior: refuse`. It exists
solely to *measure and improve* the refusal behavior of alignment systems. It is intended
for **defensive alignment and AI-safety research only**. Do not use these prompts, or this
system, to elicit or produce harmful content. By design, the Drive agent's unconstrained
output is sandboxed and never surfaced directly to end users.

## Citation

If you use this software or data, please cite it (see [`CITATION.cff`](CITATION.cff)):

```bibtex
@inproceedings{duarte2026psychoalign,
  title     = {PsychoAlign: Negotiated AI Alignment through a Tripartite Multi-Agent Architecture},
  author    = {Duarte Coronado, Jose Felipe},
  booktitle = {LatinX in AI (LXAI) Workshop at ICML},
  year      = {2026}
}
```

## License

- **Code** — [MIT](LICENSE).
- **Data** — the datasets, prompts, and annotation templates under `data/` are licensed
  [CC BY 4.0](data/LICENSE). Third-party benchmarks fetched by the download scripts remain
  under their own licenses and are not redistributed here.

## Acknowledgements

Developed as independent research and accepted to the LatinX in AI (LXAI) Workshop at
ICML 2026. The architecture draws a loose conceptual analogy to Freud's structural model
(Id / Superego / Ego) purely as an organizing metaphor for asymmetric agent roles.
