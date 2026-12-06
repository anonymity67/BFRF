# BFRF — Bayesian Forward-tested Risk Forecasting for spacecraft launch failure

BFRF forecasts how likely the next orbital launch is to fail, how much of the flight's effort a failure would destroy, and whether to fly a customer payload directly or test first. Every forecasting part is kept only if it improves a forward test on 7,240 orbital launches from Launch Library 2, in which each forecast uses only earlier launches.

## Problem statements

For each launch, BFRF answers three questions:
1. How likely is the next flight to fail?
2. If it fails, how much effort is lost?
3. Should the customer payload fly now, or should test flights fly first?

About provider experience, the paper answers three more:
1. How much safer is a provider's tenth launch than its first?
2. Does the benefit keep growing as the provider gains experience?
3. Does experience carry over to the provider's new vehicles?

## Hypotheses

- **H1** A provider's tenth launch is measurably safer than its first, after allowing for flight number and the vehicle's own record. *Holds.*
- **H2** The benefit keeps growing with experience. *Holds, with smaller steps.*
- **H3** Experience carries over to a provider's new vehicles. *Holds.*
- **H4** Heavier methods built on the same record (a fully Bayesian forecaster, a reinforcement-learning planner) improve on current practice by more than BFRF. *Does not hold.*

## Risk

**Risk = expected effort lost × x**, where expected effort lost = q × Σ_k π_k w_k (Step 5) and **x** is the financial loss per flight's worth of effort. x is a variable to be set later; until it is, risk is reported in flights of effort (x = 1).

## The procedure, step by step

| Step | Part | What it does | Method |
| --- | --- | --- | --- |
| 1 | Input | Collect and clean the launch record | Fixed cleaning rules |
| 2 | Forecasting core | Flight-number curve | Beta-binomial empirical Bayes (prior strength A = 20) |
| 3 | Forecasting core | The vehicle's own record | Gamma-Poisson Bayesian update (gamma frailty, K = 1) |
| 4 | Forecasting core | Provider experience and the failure chance q | Ridge logistic readout (Gaussian prior), four experience levels + test flag, refitted yearly |
| 5 | Forecasting core | Flight episodes, effort lost and risk | Dirichlet(0.5) shares with EM for partly labelled failures; risk = effort lost × x |
| 6 | Output | BFRF launch risk index: q, effort lost L, risk R = x · L, tier | Frozen quantile tiers; *Factfulness* report card (Rosling et al., 2018) |
| 7 | Output | Decision: fly or test first | Expected-loss choice by Monte Carlo; checked against dynamic programming and Q-learning |
| 8 | Validation | Forward test and rivals: the evidence | Prequential log loss, lineage bootstrap, placebo, posterior predictive check, prior sensitivity |
| 9 | Reproducibility | Open pipeline | `reproduce.py`; Figure 6 script |

Every file name starts with the step it belongs to.

```
BFRF/
├─ README.md, reproduce.py, requirements.txt, requirements-lock.txt
├─ input/                                    Step 1 and Step 5 inputs
│   ├─ step1_raw_ll2_launches.csv            raw Launch Library 2 export (frozen snapshot)
│   ├─ step1_launch_history.csv              cleaned record (rebuilt from the raw export)
│   ├─ step1_failure_labels.csv              hand-curated failure episode and cause labels
│   └─ step5_loss_weights.csv, step5_loss_scalars.csv   default effort pattern
├─ system/
│   ├─ bfrf/                                 the engine (python -m bfrf, run from system/)
│   │   ├─ step2_5_engine.py                 Steps 2-5: curve, vehicle record, readout, episodes
│   │   ├─ step6_explain.py, step6_checks.py, step6_memory.py   report card
│   │   ├─ step7_decision.py, step7_campaign.py                 plan choice
│   │   ├─ step8_modules.py                  module registry with each part's forward-test evidence
│   │   ├─ step8_gate.py, step8_benchmark.py, step8_synthetic.py   readout tests on synthetic data
│   │   └─ __init__.py, __main__.py, cli.py, paths.py           plumbing (no step)
│   ├─ experiments/                          one script per result, named by step
│   │   ├─ step1_export_ll2_launches.py, step1_build_launch_history.py
│   │   ├─ step2_first_flight_flag.py
│   │   ├─ step3_first_outcome_update.py
│   │   ├─ step4_provider_levels.py, step4_provider_levels_alias.py, step4_experience_checks.py
│   │   ├─ step5_episode_profile.py, step5_stage_profile_tests.py, step5_episode_spread.py, step5_episode_support.py
│   │   ├─ step6_backtest_tiers.py, step6_factfulness_quiz.py
│   │   ├─ step7_decision_uncertainty.py, step7_adaptive_policy.py, step7_rl_check.py, step7_decision_backtest.py, step7_feedback_demo.py
│   │   ├─ step8_baseline_ladder.py, step8_replicate_slices.py, step8_robustness_checks.py, step8_forecast_rivals.py, step8_bayes_checks.py,
│   │   │  step8_make_synthetic_world.py, step8_compare_real_vs_synth.py, step8_gbt_baseline.py, step8_l1_baseline.py
│   │   └─ step9_fig6_provider_levels.py
│   └─ tests/test_core.py
└─ output/                                   every result, named by the step that writes it
    ├─ step2_... to step8_... CSV files
    ├─ step8_synthetic/                      synthetic twins
    └─ step9_figures/                        Figure 6
```

The other figures are drawn by the `FiguresPack/` folder: `python FiguresPack/experiments/make_figures.py` reads `FiguresPack/data/` (copies of the `output/` CSVs) and writes `FiguresPack/figures/`; `make_framework_figure.py` draws the framework diagram.

## Run

```
cd system
python -m bfrf --lineage "S F S S" --provider-launches 12 --plans "C;TC;TTC" --payload-value 3
python -m bfrf --modules          # the module registry with each part's forward-test evidence
python tests/test_core.py
```
- `--lineage`: the vehicle's earlier flights, oldest first (S success, F failure).
- `--provider-launches`: launches the provider has flown before.
- `--plans`: C customer flight, T test flight.
- `--payload-value`: what the customer payload is worth in flights of effort; gives the recommended plan and its break-even.
- `--cost-split`: your own effort split for E1..E5.
- `--as-of 2015-01-01`: fit only on earlier launches.

## Reproduce every number

**One command:** `python reproduce.py` (from this folder) runs every step in order in a temporary copy:
- It rebuilds `input/step1_launch_history.csv` from the raw export, runs the tests and every forward test, table and decision check.
- It compares each regenerated CSV with the one in `output/` and prints PASS or FAIL per step. It exits with an error code if anything differs by more than 0.002.
- `python reproduce.py --full` adds the slow runs (synthetic world, difficulty ladder, boosted trees, L1 logistic, RL check, decision backtest; about an hour).
- `python reproduce.py --list` shows what each step writes. `--only step6_backtest_tiers,step5_episode_spread` runs just those steps.
- Your own files are never overwritten; logs go to `reproduce_logs/`.

**Set-up** (Python 3.10 or later): `python -m venv .venv`, activate it (Windows: `.venv\Scripts\activate`), then `pip install -r requirements-lock.txt` for the exact versions used (Python 3.13, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, matplotlib 3.11.2, scikit-learn 1.9.1), or `pip install -r requirements.txt` for compatible newer ones. All random numbers use fixed seeds.

**Data.** `input/step1_launch_history.csv` (7,240 orbital launches, 1962-2026; columns t, rocket_config, fail, episodes, cause, provider, test_demo, launch_mass_t). SHA-256: `b438c82d1578735917970c1bfa9bac342c99fd22634fe03ddc7248f4f9b32528`.

**Where the data comes from.** `system/experiments/step1_export_ll2_launches.py` pulls every previous launch from the Launch Library 2 API (v2.2.0, `launch/previous`, detailed mode) and saves `input/step1_raw_ll2_launches.csv` (7,449 launches, 1962-06-23 to 2026-10-27; SHA-256 `6ff044bb322a5998d713b9ea945a21803a7ff0742c916827db622b60979ad721`). The live API changes over time, so the paper uses this frozen snapshot. `system/experiments/step1_build_launch_history.py` turns it into `input/step1_launch_history.csv` with fixed rules:
- drop the 209 suborbital launches;
- sort by time;
- `fail` = failure or partial failure (16 of the 446 failures are partial);
- `test_demo` from the mission type;
- episodes and cause from `input/step1_failure_labels.csv`.

**Protocol (Step 8).** Prequential: the chain updates launch by launch and the readout is refitted each year on earlier launches only. The chain settings (A = 20, K = 1, no forgetting) were tuned on 1990-99 and frozen. Results are scored on 2000-2026 (3,056 launches, 148 failures; 187 first flights, 41 failures). Intervals resample whole vehicle lineages (3,000 draws). Log loss: lower is better. Gain: positive is better.

**Provider names.** Some scripts merge the Soviet and Russian successor agencies into one provider: step8_robustness_checks, step8_bayes_checks, step4_provider_levels_alias, step2_first_flight_flag, step3_first_outcome_update and step9_fig6_provider_levels. The others use the names as recorded. The two conventions give slightly different numbers.

## Results by step (forward test, 2000-2026)

| Step | Result | Value | Script -> output |
| --- | --- | --- | --- |
| 3-4 | Where the gain comes from | lineage factor +0.0081, provider experience +0.0059, test flag +0.0018; on first flights provider experience +0.0676 | step6_backtest_tiers.py, step8_baseline_ladder.py |
| 4 | Experience levels | odds of failure against a first-launch provider x0.64 (1-9), x0.38 (10-99), x0.31 (100+) | engine readout, full record |
| 4 | Four levels against the smooth log curve and a yes/no first-launch flag | +0.0025 [+0.0009, +0.0046] and +0.0027 [+0.0005, +0.0059] (merged names) | step4_provider_levels_alias.py -> step4_provider_levels_models.csv |
| 4 | Without SpaceX | experience gain +0.0055 [+0.0024, +0.0093] (all providers +0.0046); odds x0.67 / x0.41 / x0.32 | step4_experience_checks.py |
| 5 | Episodes | E4 upper-stage burn: 42.4% of located failures, 60.8% of expected effort lost; first in at least 99% of lineage resamples | step5_episode_profile.py, step5_episode_support.py |
| 6 | Tiers | observed 1.9 / 4.4 / 9.2 / 37.0% against forecasts 2.3 / 6.9 / 12.3 / 22.6% (Low to Critical) | step6_backtest_tiers.py -> step6_tier_table.csv |
| 7 | Decision, first-launch provider | one test pays from V = 1.08 [0.62, 3.15]; fixed plans within 1.62% of the adaptive optimum; Q-learning better than the best fixed plan in 2 of 15 simulated cases | step7_decision_uncertainty.py, step7_adaptive_policy.py, step7_rl_check.py |
| 7 | Decision on real flights (96 vehicles, flights 1-4 replayed) | no planner clearly beats the FAA-style forecast with the expected-loss plan; Q-learning on it -0.014 [-0.031, 0.000] (free tests) and +0.001 [0.000, +0.002] (tests cost 0.5 flight); BFRF plans against FAA-style plans +0.106 [-0.096, +0.315] and -0.032 [-0.116, +0.050] | step7_decision_backtest.py -> step7_decision_backtest.csv |
| 8 | BFRF log loss, all launches / first flights | 0.1621 / 0.4607 | step8_baseline_ladder.py -> step8_results_baselines.csv |
| 8 | Gain over the FAA-style flight-number table | +0.0157 [+0.0091, +0.0254]; first flights +0.0970 [+0.0517, +0.1452] | step8_baseline_ladder.py |
| 8 | Practice-style rivals (BFRF gain) | FAA-style + yes/no experience: +0.0155 [+0.0089, +0.0251]; NASA-style: +0.0059 [+0.0003, +0.0105] | step4_experience_checks.py -> step4_experience_checks.csv |
| 8 | Heavier rivals (BFRF gain) | boosted trees +0.0029 [-0.0006, +0.0057]; fully Bayesian +0.0002 [-0.0002, +0.0006]; fully Bayesian + lineage draws +0.0004 [-0.0002, +0.0014] | step8_forecast_rivals.py -> step8_forecast_rivals.csv |
| 8 | Posterior predictive check (groups inside the 95% range, of 13) | BFRF 12, fully Bayesian 12, trees 7, FAA-style table 6, running rate 4 | step8_forecast_rivals.py -> step8_ppc_groups.csv |
| 8 | Placebo (experience shuffled within year, 300 times) | p = 0.003 | step8_robustness_checks.py -> step8_robustness_checks.csv |
| 8 | First flights (187, 21.9% failed) | BFRF forecasts 17.4% on average (names as recorded) | step8_forecast_rivals.py |
| 8 | Prior sensitivity (25 settings of A and K) | log loss 0.1620 to 0.1649; gain over the table positive in all 25 (merged names) | step8_bayes_checks.py -> step8_bayes_checks.csv |

**Candidates tested and not adopted** (registry, `python -m bfrf --modules`): launch-site factor, launch mass, a stronger first-outcome update, a first-flight flag, per-lineage and per-level episode profiles, a small neural-network readout, a constant-step value update, a stand-down effect, a spiking readout and an RL planner.

## Limits

- Public orbital launches only; no engineering, test or inspection data; not a certification.
- First flights are under-forecast (17.4% against 21.9%), and established providers over-forecast; the report card says so.
- Provider experience and the test flag are associations found after trying several features; the test label may have been assigned after the outcome.
- Only 121 of 446 failures have a recorded episode (107 from 2000), so the episode profile describes modern launches.
- The default effort pattern is time-based and partly assumed; reusable vehicles with a recovery phase are not covered.
- The financial value x is not yet set; risk is in flights of effort until it is.
- Decisions are not validated on real outcomes: replayed on 96 new vehicles, no planner clearly beat the FAA-style forecast with a plain plan.
