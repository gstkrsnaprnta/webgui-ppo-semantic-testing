# Web GUI PPO Semantic Testing

Research prototype for automated Web GUI testing with PPO as the primary explorer and a semantic recovery assistant that activates only during stagnation.

## Current milestone

The repository is bootstrapped for the foundation phase described in `SYSTEM_REQUIREMENTS_AND_PLAN.md.md`:

- project structure aligned with the design document
- Pydantic data contracts as the implementation source of truth
- config loading for JSON and optional YAML
- SQLite WAL bootstrap with repositories for targets and runs
- FastAPI app with healthcheck and target/run registration endpoints
- CLI for database initialization, schema export, target registration, local API serving, and browser smoke checks
- Selenium-based local WebDriver manager with explicit wait helpers and session metadata contracts
- DOM extractor based on `execute_script` with accessible-name-first metadata normalization
- Gymnasium environment builder with fixed observation tensors, fixed action maps, and prototype reward logic
- PPO baseline with Stable-Baselines3, optional action masking, and checkpoint persistence
- Rule-based stagnation detector with fixed-window signals for semantic recovery handoff
- Semantic assistant with sanitized planning context, rule-engine recovery plans, and action-space mapping
- Run-scoped JSONL logging, SQLite DB sinks, screenshot/DOM/state artifacts, and summary/manifest generation
- Evaluation pipeline for relative coverage, failure dedup, baseline-vs-proposal deltas, and JSON/Markdown/CSV reports
- Experiment runner for target, variant, and seed matrices with automatic evaluation artifact generation

## Python environment

Use a project-local virtual environment so the research dependencies stay isolated from the laptop's global Python installation.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .[dev]
```

If you want a one-command setup, use:

```bash
./scripts/bootstrap_venv.sh
```

## Quick start

```bash
source .venv/bin/activate
webgui-ppo init-db
webgui-ppo register-target configs/targets/demo_target.json
webgui-ppo browser-smoke configs/targets/demo_target.json
webgui-ppo dom-smoke configs/targets/demo_target.json
webgui-ppo env-smoke configs/targets/demo_target.json
webgui-ppo ppo-smoke configs/targets/demo_target.json configs/experiments/ppo_baseline_smoke.json
webgui-ppo stagnation-smoke configs/targets/demo_target.json
webgui-ppo semantic-smoke configs/targets/demo_target.json configs/experiments/ppo_semantic_smoke.json
webgui-ppo artifact-smoke configs/targets/demo_target.json configs/experiments/ppo_semantic_smoke.json
webgui-ppo evaluate-runs --db-path artifacts/system.db --target-id demo_target
webgui-ppo run-experiment configs/experiments/experiment_smoke.json
python scripts/run_local_demo_experiment.py
webgui-ppo serve-api
```

Healthcheck:

```bash
curl http://127.0.0.1:8000/healthz
```

## Repository layout

```text
configs/
  experiments/
  targets/
src/webgui_ppo_semantic_testing/
  api/
  agents/
  cli/
  config/
  contracts/
  core/
  env/
  evaluation/
  experiments/
  extractors/
  semantics/
  storage/
  telemetry/
tests/
  fixtures/
  unit/
artifacts/
docker/
scripts/
```

## Notes

- SQLite in WAL mode is the default storage backend for the prototype.
- YAML config support is optional and activates automatically when `PyYAML` is installed.
- WebDriver integration currently targets local Chrome/Chromium, Firefox, and Edge through Selenium 4.
- Implicit wait is intentionally fixed to `0` and page synchronization is handled with explicit waits.
- Browser control, DOM extraction, the Gymnasium environment builder, PPO baseline training, stagnation detection, semantic recovery, run-scoped artifact capture, the evaluation pipeline, and the experiment runner are now bootstrapped for end-to-end research prototype runs.

## Browser smoke test

Use this to verify that Selenium can create a local browser session from a target config:

```bash
source .venv/bin/activate
webgui-ppo browser-smoke configs/targets/demo_target.json
```

Helpful overrides:

```bash
webgui-ppo browser-smoke configs/targets/demo_target.json --browser firefox
webgui-ppo browser-smoke configs/targets/demo_target.json --headed
webgui-ppo browser-smoke configs/targets/demo_target.json --page-load-timeout-seconds 45
```

If the machine does not yet have a supported browser installed, the smoke command will fail with a descriptive Selenium session error. That is expected until the browser prerequisite is available.

## DOM extractor smoke test

Use this to open the target in Selenium and print the normalized `PageSnapshot` JSON:

```bash
source .venv/bin/activate
webgui-ppo dom-smoke configs/targets/demo_target.json
```

Helpful overrides:

```bash
webgui-ppo dom-smoke configs/targets/demo_target.json --max-elements 64
webgui-ppo dom-smoke configs/targets/demo_target.json --include-hidden
webgui-ppo dom-smoke configs/targets/demo_target.json --browser firefox
```

## Environment smoke test

Use this to boot the full `gym.Env`, run `reset()`, then execute a few mapped actions:

```bash
source .venv/bin/activate
webgui-ppo env-smoke configs/targets/demo_target.json --steps 3
```

Helpful overrides:

```bash
webgui-ppo env-smoke configs/targets/demo_target.json --max-episode-steps 10
webgui-ppo env-smoke configs/targets/demo_target.json --browser firefox
webgui-ppo env-smoke configs/targets/demo_target.json --headed
```

## PPO smoke training

Use this to run a short PPO baseline training session, save a checkpoint, reload it, and preview one predicted action:

```bash
source .venv/bin/activate
webgui-ppo ppo-smoke configs/targets/demo_target.json configs/experiments/ppo_baseline_smoke.json --total-timesteps 32
```

Helpful notes:

```bash
# SB3 collects at least n_steps transitions per rollout, so keep total_timesteps >= n_steps.
webgui-ppo ppo-smoke configs/targets/demo_target.json configs/experiments/ppo_baseline_smoke.json --total-timesteps 64
```

## Stagnation smoke test

Use this to run the environment with a simple action loop and inspect the detector output per step:

```bash
source .venv/bin/activate
webgui-ppo stagnation-smoke configs/targets/demo_target.json --steps 8
```

Helpful overrides:

```bash
webgui-ppo stagnation-smoke configs/targets/demo_target.json --window-size 10
webgui-ppo stagnation-smoke configs/targets/demo_target.json --no-new-state-steps 6
webgui-ppo stagnation-smoke configs/targets/demo_target.json --same-page-ratio-threshold 0.6
```

## Semantic assistant smoke test

Use this to run the environment until stagnation is detected, build a sanitized semantic request, and generate a recovery plan with the rule engine:

```bash
source .venv/bin/activate
webgui-ppo semantic-smoke configs/targets/demo_target.json configs/experiments/ppo_semantic_smoke.json --steps 8
```

Helpful overrides:

```bash
webgui-ppo semantic-smoke configs/targets/demo_target.json configs/experiments/ppo_semantic_smoke.json --window-size 4
webgui-ppo semantic-smoke configs/targets/demo_target.json configs/experiments/ppo_semantic_smoke.json --no-new-state-steps 2 --no-new-element-steps 2
webgui-ppo semantic-smoke configs/targets/demo_target.json configs/experiments/ppo_semantic_smoke.json --failed-action-ratio-threshold 0.3
```

## Artifact smoke test

Use this to run the environment with SQLite event sinks and artifact capture enabled. The command creates a `Run`, writes `events.jsonl`, stores normalized DB rows, and saves screenshot/DOM/state artifacts plus `summary.json` and `manifest.json`.

```bash
source .venv/bin/activate
webgui-ppo artifact-smoke configs/targets/demo_target.json configs/experiments/ppo_semantic_smoke.json --steps 4
```

Helpful overrides:

```bash
webgui-ppo artifact-smoke configs/targets/demo_target.json configs/experiments/ppo_semantic_smoke.json --db-path artifacts/system.db
webgui-ppo artifact-smoke configs/targets/demo_target.json configs/experiments/ppo_semantic_smoke.json --artifacts-root artifacts
webgui-ppo artifact-smoke configs/targets/demo_target.json configs/experiments/ppo_semantic_smoke.json --window-size 4 --no-new-state-steps 2 --no-new-element-steps 2
```

API note:

```bash
curl "http://127.0.0.1:8000/api/v1/runs/<run_id>/events?cursor=0&limit=20"
```

## Evaluation pipeline

Use this to aggregate completed runs, compute relative coverage and failure metrics, then write JSON/Markdown/CSV comparison reports.

```bash
source .venv/bin/activate
webgui-ppo evaluate-runs --db-path artifacts/system.db --target-id demo_target --output-dir artifacts/evaluations/demo_target_latest
```

Helpful overrides:

```bash
webgui-ppo evaluate-runs --db-path artifacts/system.db --run-id run_abc123 --run-id run_def456
webgui-ppo evaluate-runs --db-path artifacts/system.db --target-id demo_target --baseline-variant ppo --proposal-variant ppo_semantic
```

API note:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/evaluations/compare \
  -H 'Content-Type: application/json' \
  -d '{"target_id":"demo_target","baseline_variant":"ppo","proposal_variant":"ppo_semantic"}'
```

## Experiment runner

Use this to execute an experiment plan across configured targets, variants, and seeds. The runner creates run records, captures artifacts, and writes evaluation reports for the generated runs.

```bash
source .venv/bin/activate
webgui-ppo run-experiment configs/experiments/experiment_smoke.json --db-path artifacts/system.db --artifacts-root artifacts
```

Outputs:

```text
artifacts/<run_id>/
artifacts/evaluations/<experiment_name>/<target_id>/latest/
artifacts/experiments/<experiment_name>/experiment_result.json
```

Prototype note: `random`, `ppo`, and `ppo_semantic` are orchestrated as instrumented rollouts first. PPO checkpoint training remains available through `ppo-smoke`, while this runner prioritizes comparable end-to-end telemetry for research evaluation.

## Local demo target

Use this deterministic target when you want a stable end-to-end Selenium validation that does not depend on an external website.

```bash
source .venv/bin/activate
python scripts/run_local_demo_experiment.py
```

The validation script serves [local_targets/demo_app/index.html](local_targets/demo_app/index.html), runs `configs/experiments/local_demo_experiment_smoke.json`, and writes isolated outputs under:

```text
artifacts/local_demo/
artifacts/local_demo_system.db
```

For manual browser smoke checks, start the target in one terminal:

```bash
source .venv/bin/activate
python scripts/serve_local_demo.py --port 8765
```

Then run commands such as:

```bash
webgui-ppo browser-smoke configs/targets/local_demo_target.json
webgui-ppo dom-smoke configs/targets/local_demo_target.json
webgui-ppo env-smoke configs/targets/local_demo_target.json --steps 3
webgui-ppo run-experiment configs/experiments/local_demo_experiment_smoke.json --db-path artifacts/local_demo_system.db --artifacts-root artifacts/local_demo
```
