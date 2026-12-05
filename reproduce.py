"""One command to reproduce every number in the paper and check it against the shipped files.

    python reproduce.py            quick set: data rebuild from the raw export, tests, all forward tests, tables and decision checks (a few minutes)
    python reproduce.py --full     adds the slow runs: synthetic world, difficulty ladder, boosted trees, L1 logistic, RL check (about an hour)
    python reproduce.py --only step6_backtest_tiers,step5_episode_spread       run just those steps
    python reproduce.py --list     show the steps and what each one writes

How it works: the project is copied to a temporary folder, every script is run there (so your own files are never overwritten), and each CSV it writes
is compared with the CSV that ships in output/ (or input/ for the rebuilt launch file). A step PASSes when every number agrees within the tolerance (default 0.002 absolute and relative; the paper reports 3-4 decimals).
Nothing is typed in by hand: every table and figure input in output/ is written by one of the scripts listed here. Before each step its output files are deleted from the temporary copy, so a step passes only if it really rewrites them. All random numbers use fixed seeds.
Exit code 0 = everything reproduced; 1 = at least one step failed. A log of each step is kept in reproduce_logs/.
"""
import argparse, hashlib, os, platform, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent
# name, command (relative to the copy), files it writes (relative to the copy), slow?
STEPS = [
    ("step1_build_launch_history", ["system/experiments/step1_build_launch_history.py"],                                               ["input/step1_launch_history.csv"],          False),
    ("tests",              ["system/tests/test_core.py"],                                                                  [],                                   False),
    ("step2_first_flight_flag",  ["system/experiments/step2_first_flight_flag.py"],                                                    ["output/step2_first_flight_flag.csv"],       False),
    ("step3_first_outcome_update", ["system/experiments/step3_first_outcome_update.py"],                                              ["output/step3_first_outcome_update.csv", "output/step3_first_outcome_update_synth.csv"], False),
    ("step4_experience_checks",  ["system/experiments/step4_experience_checks.py"],                                                    ["output/step4_experience_checks.csv"],       False),
    ("step4_provider_levels_alias",    ["system/experiments/step4_provider_levels_alias.py"],                                                ["output/step4_provider_levels_models.csv", "output/step4_provider_levels_table.csv"], False),
    ("step4_provider_levels", ["system/experiments/step4_provider_levels.py"],                                                      [],                                   False),
    ("step5_episode_profile",    ["system/experiments/step5_episode_profile.py"],                                                      ["output/step5_episode_profile.csv"],         False),
    ("step5_stage_profile_tests", ["system/experiments/step5_stage_profile_tests.py"],                                                 ["output/step5_stage_profile_tests.csv"],     False),
    ("step5_episode_spread",     ["system/experiments/step5_episode_spread.py"],                                                       ["output/step5_episode_spread.csv"],          False),
    ("step5_episode_support",    ["system/experiments/step5_episode_support.py"],                                                      ["output/step5_episode_support.csv"],         False),
    ("step6_backtest_tiers",           ["system/experiments/step6_backtest_tiers.py"],                                                             ["output/step6_tier_table.csv"],              False),
    ("step6_factfulness_quiz",   ["system/experiments/step6_factfulness_quiz.py"],                                                     ["output/step6_factfulness_quiz.csv"],        False),
    ("step7_adaptive_policy",    ["system/experiments/step7_adaptive_policy.py"],                                                      ["output/step7_adaptive_policy.csv"],         False),
    ("step7_decision_uncertainty", ["system/experiments/step7_decision_uncertainty.py"],                                               ["output/step7_decision_uncertainty.csv"],    False),
    ("step7_feedback_demo",      ["system/experiments/step7_feedback_demo.py"],                                                        [],                                   False),
    ("step7_rl_check",           ["system/experiments/step7_rl_check.py", "1000000"],                                                  ["output/step7_rl_check.csv"],                True),
    ("step7_decision_backtest",  ["system/experiments/step7_decision_backtest.py"],                                             ["output/step7_decision_backtest.csv"],       True),
    ("step8_robustness_checks",  ["system/experiments/step8_robustness_checks.py"],                                                    ["output/step8_robustness_checks.csv"],       False),
    ("step8_baseline_ladder",    ["system/experiments/step8_baseline_ladder.py"],                                                      ["output/step8_results_baselines.csv"],       False),
    ("step8_replicate_slices",   ["system/experiments/step8_replicate_slices.py"],                                                     ["output/step8_results_slices.csv"],          False),
    ("step8_forecast_rivals",    ["system/experiments/step8_forecast_rivals.py"],                                                      ["output/step8_forecast_rivals.csv", "output/step8_ppc_groups.csv"], False),
    ("step8_bayes_checks",       ["system/experiments/step8_bayes_checks.py"],                                                         ["output/step8_bayes_checks.csv"],            False),
    ("step8_make_synthetic_world",    ["system/experiments/step8_make_synthetic_world.py"],                                                 ["output/step8_synthetic/launch_history_synth_totals.csv", "output/step8_synthetic/launch_history_synth_rich.csv"], True),
    ("step8_compare_real_vs_synth", ["system/experiments/step8_compare_real_vs_synth.py"],                                            [],                                   True),
    ("step8_ladder_benchmark",   ["-m", "bfrf.step8_benchmark", "--seeds", "5", "--out", "output/step8_ladder_results.csv"],      ["output/step8_ladder_results.csv"],          True),
    ("step8_gbt_baseline",       ["system/experiments/step8_gbt_baseline.py", "--seeds", "5", "--out", "output/step8_gbt_ladder.csv"],         ["output/step8_gbt_ladder.csv"],              True),
    ("step8_l1_baseline",        ["system/experiments/step8_l1_baseline.py", "--seeds", "5", "--out", "output/step8_l1_ladder.csv"],           ["output/step8_l1_ladder.csv"],               True),
    ("step9_fig6_provider_levels", ["system/experiments/step9_fig6_provider_levels.py"],                                               [],                                   False),
]
README_SHA = re.compile(r"SHA-256: `([0-9a-f]{64})`")


def compare(new: Path, old: Path, tol: float):
    """Return (ok, message). Same columns and rows; numbers within tol; text identical."""
    if not old.exists(): return False, f"no shipped copy of {old.name} to compare with"
    if not new.exists(): return False, f"{new.name} was not written"
    a, b = pd.read_csv(new), pd.read_csv(old)
    if list(a.columns) != list(b.columns): return False, f"columns differ: {list(a.columns)} vs {list(b.columns)}"
    if len(a) != len(b): return False, f"{len(a)} rows vs {len(b)} shipped"
    worst = 0.0
    for c in a.columns:
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            x, y = a[c].to_numpy(float), b[c].to_numpy(float)
            if np.isnan(x).tolist() != np.isnan(y).tolist(): return False, f"missing values differ in '{c}'"
            m = ~np.isnan(x)
            d = np.abs(x[m] - y[m]); lim = tol + tol * np.abs(y[m])
            if (d > lim).any(): i = int(np.argmax(d - lim)); return False, f"'{c}' row {i + 2}: got {x[m][i]:.6g}, shipped {y[m][i]:.6g}"
            worst = max(worst, float(d.max()) if d.size else 0.0)
        elif not a[c].astype(str).equals(b[c].astype(str)):
            i = int(np.argmax((a[c].astype(str) != b[c].astype(str)).to_numpy())); return False, f"'{c}' row {i + 2}: got {a[c][i]!r}, shipped {b[c][i]!r}"
    return True, f"{len(a)} rows, largest difference {worst:.2g}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true", help="also run the slow steps")
    ap.add_argument("--only", default="", help="comma-separated step names")
    ap.add_argument("--tol", type=float, default=0.002, help="absolute and relative tolerance for numbers (default 0.002)")
    ap.add_argument("--list", action="store_true"); r = ap.parse_args()
    if r.list:
        for n, cmd, outs, slow in STEPS: print(f"{n:22s} {'slow ' if slow else 'quick'}  writes: {', '.join(outs) or '(runs without error)'}")
        return 0
    want = {s.strip() for s in r.only.split(",") if s.strip()}
    steps = [s for s in STEPS if (s[0] in want if want else (r.full or not s[3]))]
    if want and want - {s[0] for s in STEPS}: print("unknown step(s):", ", ".join(sorted(want - {s[0] for s in STEPS}))); return 1
    print(f"Python {platform.python_version()} on {platform.system()} | " + ", ".join(f"{m} {__import__(m).__version__}" for m in ("numpy", "pandas", "matplotlib", "scipy", "sklearn") if _has(m)))
    tmp = Path(tempfile.mkdtemp(prefix="bfrf_repro_")); work = tmp / "BFRF"
    shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns("__pycache__", "reproduce_logs", "step9_figures", ".git"))
    for f in work.rglob("*"):                      # make the copy writable (a zip or a git checkout can leave files read-only)
        try: f.chmod(f.stat().st_mode | 0o200)
        except OSError: pass
    logs = ROOT / "reproduce_logs"; logs.mkdir(exist_ok=True)
    env = dict(os.environ, PYTHONHASHSEED="0", MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(work / "system"))
    rows = []
    # data integrity: the launch file must be the one the paper used
    sha = hashlib.sha256((ROOT / "input" / "step1_launch_history.csv").read_bytes()).hexdigest()
    m = README_SHA.search((ROOT / "README.md").read_text(encoding="utf-8")); want_sha = m.group(1) if m else None
    rows.append(("step1_launch_history.csv checksum", sha == want_sha, "matches the SHA-256 in README.md" if sha == want_sha else f"got {sha[:12]}..., README says {str(want_sha)[:12]}...", 0.0))
    for name, cmd, outs, slow in steps:
        for o in outs: (work / o).unlink(missing_ok=True)      # the step must write its own output; a stale copy of the shipped file must not let it pass
        t0 = time.time(); p = subprocess.run([sys.executable, *cmd], cwd=work, env=env, capture_output=True, text=True)
        dt = time.time() - t0; (logs / f"{name}.log").write_text(p.stdout + ("\n--- stderr ---\n" + p.stderr if p.stderr else ""), encoding="utf-8")
        if p.returncode != 0: rows.append((name, False, "script failed: " + (p.stderr.strip().splitlines() or ["see log"])[-1][:140], dt)); print(f"  FAIL  {name}", flush=True); continue
        if name == "tests":
            bad = [l for l in p.stdout.splitlines() if l.strip() and not l.startswith("ok")]; n_ok = sum(l.startswith("ok") for l in p.stdout.splitlines())
            rows.append((name, not bad and n_ok > 0, f"{n_ok} tests ok" + (f"; unexpected output: {bad[0][:100]}" if bad else ""), dt)); print(f"  {'PASS' if not bad else 'FAIL'}  {name}", flush=True); continue
        ok, msgs = True, []
        for o in outs:
            good, msg = compare(work / o, ROOT / o, r.tol); ok &= good; msgs.append(f"{Path(o).name}: {msg}")
        rows.append((name, ok, "; ".join(msgs) or "ran without error", dt)); print(f"  {'PASS' if ok else 'FAIL'}  {name}", flush=True)
    print("\n" + "-" * 100); allok = True
    for n, ok, msg, dt in rows: allok &= ok; print(f"{'PASS' if ok else 'FAIL'}  {n:28s} {dt:6.0f}s  {msg}")
    print("-" * 100); print("ALL REPRODUCED" if allok else "SOME STEPS DID NOT REPRODUCE (see reproduce_logs/)")
    if not r.full and not want: print("Quick set only. Run `python reproduce.py --full` for the slow steps (ladder, boosted trees, L1, RL check, synthetic world).")
    shutil.rmtree(tmp, ignore_errors=True); return 0 if allok else 1


def _has(m):
    try: __import__(m); return True
    except Exception: return False


if __name__ == "__main__": sys.exit(main())
