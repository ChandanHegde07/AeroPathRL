# QA Test Plan — AeroPath RL

## Objective

Validate that the drone-navigation simulator produces safe, valid Gymnasium interactions and that reward logic preserves the intended safety priorities before a model is trained or evaluated.

## Scope and risk

| Area | Risk if it fails | Test approach |
| --- | --- | --- |
| Environment contract | Training/evaluation crashes or learns from invalid observations | Reset/step smoke tests; observation-space assertions |
| Action handling | Unsafe or malformed controller output corrupts simulation state | Invalid-input and clipping tests |
| Reward shaping | Agent is incentivized to collide or ignores goals | Unit tests for goal/collision precedence and directional progress |
| Sensors/state | Model consumes out-of-range or wrongly shaped input | Boundary, dimension, padding, and normalization tests |
| Reproducibility | Results cannot be investigated or compared | Same-seed reset regression test |

## Entry and exit criteria

- **Entry:** dependencies installed with `pip install -r requirements-dev.txt`.
- **Exit:** all automated tests pass; no failing smoke test; each defect has a reproducible report with environment, seed, expected result, and actual result.

## Test execution

```bash
pytest
pytest -m smoke
pytest --cov=environment --cov-report=term-missing
```

## Exploratory scenarios

1. Run batches at easy, medium, and hard difficulty and compare collision and success rates.
2. Use fixed seeds to reproduce a collision, then attach the trajectory CSV and reward breakdown to the defect.
3. Drive the drone toward every boundary and an obstacle edge; verify termination, info flags, and penalty behavior.
4. Repeat evaluation with deterministic and stochastic actions to spot instability or distribution shifts.

## Defect severity guide

| Severity | Meaning | Example |
| --- | --- | --- |
| Critical | Unsafe or invalid result blocks reliable training | NaN observations or collisions recorded as successful episodes |
| High | Core navigation result is incorrect | Goal reward applied after a collision |
| Medium | Important feature has a workaround | Sensor reading is misreported but the episode continues |
| Low | Cosmetic/documentation issue | Metric label is unclear |
