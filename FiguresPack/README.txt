FIGURES PACK  (paper figures 1-10) for BFRF, the Bayesian Factful Risk Forecasting framework

What is here
  figures/      PNG (300 dpi) and vector PDF for Fig 0 to Fig 10.
  data/         the CSV files the figures are drawn from (copies of what the BFRF scripts write to BFRF/output).
  experiments/make_figures.py   draws Fig 1 to 5 and Fig 7 to 10 from data/ only. Needs pandas, numpy, matplotlib.
  experiments/make_framework_figure.py   draws Fig 0, the framework diagram (no data).

Style: short titles, no footnotes, no hand-typed numbers; the paper captions carry the details.

To redraw Fig 1-5 and 7-10:   python experiments/make_figures.py
Fig 6 (provider levels over time) is drawn from the launch file itself:   BFRF\system\experiments\step9_fig6_provider_levels.py

Where every figure comes from  (the numbers are computed, never typed in)
  Fig 0  BFRF framework overview (diagram, no data)
         python experiments/make_framework_figure.py
  Fig 1  five episodes: share of failures, and effort lost if that episode fails
         data/step5_episode_profile.csv   <- BFRF: python system/experiments/step5_episode_profile.py
  Fig 2  baseline ladder (is each added piece better than a simpler rule?)
         data/step8_results_baselines.csv <- BFRF: python system/experiments/step8_baseline_ladder.py
  Fig 3  provider experience on first flights, by period
         data/step8_results_slices.csv    <- BFRF: python system/experiments/step8_replicate_slices.py
  Fig 4  tiers: predicted vs observed failure rate
         data/step6_tier_table.csv        <- BFRF: python system/experiments/step6_backtest_tiers.py
  Fig 5  gate ladder (synthetic worlds; supplementary, the spiking branch is unproven): skill share of three readouts
         data/step8_ladder_results.csv    <- BFRF: cd system && python -m bfrf.step8_benchmark --seeds 5 --out ../output/step8_ladder_results.csv
         data/step8_gbt_ladder.csv        <- BFRF: python system/experiments/step8_gbt_baseline.py --seeds 5 --out data/step8_gbt_ladder.csv
         data/step8_l1_ladder.csv         <- BFRF: python system/experiments/step8_l1_baseline.py --seeds 5 --out data/step8_l1_ladder.csv
  Fig 6  provider levels (descriptive)
         BFRF: python system/experiments/step9_fig6_provider_levels.py   (reads BFRF/input/step1_launch_history.csv; writes BFRF/output/step9_figures, copy them here)
  Fig 7  forecast layer: BFRF's gain over each rival (running rate, FAA-style table, boosted trees, fully Bayesian, fully Bayesian + lineage draws)
         data/step8_forecast_rivals.csv   <- BFRF: python system/experiments/step8_forecast_rivals.py
         data/step4_experience_checks.csv <- BFRF: python system/experiments/step4_experience_checks.py (FAA-style and NASA-style practice rivals)
  Fig 8  decision layer: extra loss over the exact best policy, BFRF's plan choice against a reinforcement-learning agent
         data/step7_rl_check.csv          <- BFRF: python system/experiments/step7_rl_check.py
  Fig 9  posterior predictive check: observed against expected failures by group, BFRF and the fully Bayesian rival
         data/step8_ppc_groups.csv        <- BFRF: python system/experiments/step8_forecast_rivals.py
  Fig 10 prior sensitivity: forward log loss over 25 prior settings (A, K)
         data/step8_bayes_checks.csv      <- BFRF: python system/experiments/step8_bayes_checks.py

To rebuild every number from the raw launch file first, run  python reproduce.py  in BFRF, then copy the CSVs from BFRF/output into data/ here.

All the forward-test scripts use the same protocol: every prediction uses only earlier launches, settings tuned on 1990-99 and frozen, scored on 2000 onward (3,056 launches, 148 failures), intervals from a bootstrap that resamples whole vehicle lineages.
Direction: log loss lower is better; gain and skill share higher is better.

Episodes (since v0.7): E1 pad & liftoff, E2 first-stage ascent, E3 staging, E4 upper-stage burn, E5 orbit insertion & deployment.
The tier edges used in Fig 4 are the ones shipped in the engine (4.9%, 10.1%, 16.1%). Provider experience enters BFRF as four levels (first launch, 1-9, 10-99, 100+ earlier launches).
