import sys, numpy as np, pandas as pd
sys.path.insert(0, "."); from bfrf.step2_5_engine import Engine, hazards_from, em_profile, K
from bfrf.paths import data_path
from bfrf.step7_campaign import simulate
from bfrf.step6_explain import facts, render, verify, render_body
from bfrf.step8_modules import MODULES
eng = Engine()
def test_stage_probs_sum_to_q():
    pr = eng.predict([0, 1, 0]); assert abs(pr["stage_prob"].sum() - pr["q"]) < 1e-9
def test_hazards_valid():
    p, f = hazards_from(0.2, eng.pi); assert (p >= 0).all() and (p <= 1).all() and abs(f.sum() - 0.2) < 1e-12
def test_failure_raises_risk_success_lowers():
    a, b, c = eng.predict([]), eng.predict([1]), eng.predict([0, 0, 0])
    assert b["ratio"] > 1 > c["ratio"] and b["q"] > a["q"] * 0 and c["q"] < eng.predict([0,0,1])["q"]
def test_gamma_posterior_mean_matches_ratio():
    st = eng.lineage_state([1, 0, 0]); r = np.random.default_rng(0).gamma(st["shape"], 1 / st["rate"], 200000)
    assert abs(r.mean() - st["ratio"]) < 0.02
def test_as_of_blocks_future():
    e1 = Engine(as_of="2010-01-01"); h = pd.read_csv(data_path("step1_launch_history.csv"), parse_dates=["t"])
    h2 = h.copy(); h2.loc[h2.t >= "2010-01-01", "fail"] = 1 - h2.loc[h2.t >= "2010-01-01", "fail"]
    e2 = Engine(h2, as_of="2010-01-01"); assert np.allclose(e1.curve, e2.curve) and e1.h.t.max() < pd.Timestamp("2010-01-01", tz="UTC")
def test_campaign_probabilities_in_range_and_customer_only_matches_predict():
    s = simulate(eng, [0, 0], "C", n_sims=200000); assert abs(s["p_customer_flight_fails"] - eng.predict([0, 0])["q"]) < 0.01
def test_verify_catches_invented_number():
    pr = eng.predict([0]); F = facts(pr, [0], [simulate(eng, [0], "TC", 5000)]); t = render(F)
    assert verify(t, F) == [] and verify(t + " Risk is 77.7%.", F) == ["77.7"]
def test_score_and_tier_monotone():
    order=["Low","Medium","High","Critical"]; a=eng.predict([0,0,0,0,0]); b=eng.predict([]); c=eng.predict([1,1])
    assert a["risk_score"]<b["risk_score"] and order.index(a["tier"])<=order.index(b["tier"])<=order.index(c["tier"]) and abs(b["risk_score"]-100*b["q"]*b["effort_if_fail"])<1e-9
def test_failed_modules_stay_off():
    assert not any(MODULES[k]["on"] for k in ("ldf_package", "discounting", "stage_by_lineage", "stage_by_level", "reservoir", "spiking_readout", "site_factor", "vehicle_size"))
def _F(l=(0,1)):
    return facts(eng.predict(list(l)), list(l), [simulate(eng, list(l), "TC", 4000)])
def test_new_vehicle_gets_asterisk_note_and_experienced_one_does_not():
    from bfrf.step6_explain import finish, render_body
    F0 = facts(eng.predict([]), [], []); F1 = facts(eng.predict([0, 1]), [0, 1], [])
    t0, t1 = finish(render_body(F0), F0), finish(render_body(F1), F1)
    assert "FAILURE CHANCE %s%%*" % F0["next_flight_failure_pct"] in t0 and "starting estimate for a first flight" in t0
    assert "*" not in t1 and "starting estimate for a first flight" not in t1
def test_checks_judge_meaning_not_form():
    from bfrf.step6_explain import problems
    F = facts(eng.predict([0]), [0], [simulate(eng, [0], "TC", 4000)]); base = render_body(F)
    assert problems(base + " This is not a guarantee.", F) == [] and problems(base + " Success is guaranteed.", F) != []
    pct2 = round(100 * F["plans"][0]["p_any_failure"], 2); assert problems(base + f" Any failure: {pct2}%.", F) == []
    assert problems(base + " Any failure: 41.3%.", F) != []
def test_framing_rules():
    from bfrf.step6_explain import framing_problems, framing_default
    F = facts(eng.predict([0] * 5), [0] * 5, [])
    assert framing_problems(framing_default(F), F) == []
    assert framing_problems("The risk is 4.3 percent.", F) != [] and framing_problems("Risk looks higher than usual.", F) != []
    assert framing_problems("Your record looks better than typical, an estimate and not a promise.", F) == []
    assert framing_problems("This is guaranteed to work and looks better than typical.", F) != []
def test_provider_experience_lowers_risk_and_test_flights_raise_it():
    a, b = eng.predict([], 0)["q"], eng.predict([], 50)["q"]; assert b < a
    assert eng.predict([0], 1, test=1)["q"] > eng.predict([0], 1, test=0)["q"] and eng.readout_w[2] < 0 and eng.readout_w[2] > eng.readout_w[3] > eng.readout_w[4] and eng.readout_w[-1] > 0
    no = Engine(candidates=()); assert abs(no.predict([0], 1, test=1)["q"] - no.predict([0], 1, test=0)["q"]) < 1e-12
def test_planner_treats_T_as_riskier_than_C_and_provider_grows_with_plan():
    # same flight numbers and provider counts, only the label differs: the T copy of a flight must fail more often than the C copy
    r = np.full(4, 1.0); q = lambda k: float(eng.readout(np.clip(eng.p_curve(2) * r[:1], 1e-4, .95), 1, k)[0])
    assert q(1) > q(0)
    s = simulate(eng, [], "TC", 60000); assert s["p_customer_flight_fails"] < simulate(eng, [], "C", 60000)["p_customer_flight_fails"]
def test_readout_uses_only_launches_before_as_of():
    e1 = Engine(as_of="2005-01-01"); h = pd.read_csv(data_path("step1_launch_history.csv"), parse_dates=["t"]); h2 = h.copy()
    late = h2.t >= "2005-01-01"; h2.loc[late, "fail"] = 1 - h2.loc[late, "fail"]; h2.loc[late, "provider"] = "X"
    e2 = Engine(h2, as_of="2005-01-01"); assert np.allclose(e1.readout_w, e2.readout_w)
def test_gate_routes_counts_world_to_logistic_and_timing_world_to_lag_features():
    from bfrf.step8_gate import gate; from bfrf.step8_synthetic import make_world
    assert gate(None, np.array([0, 1]))["rung"] == "logistic_totals"
    ra = [gate(*make_world("A", 6000, seed=100 + s))["rung"] for s in range(3)]; rb = [gate(*make_world("B", 6000, seed=100 + s))["rung"] for s in range(3)]
    assert ra == ["logistic_totals"] * 3 and rb == ["logistic_temporal_features"] * 3
def test_gate_refuses_when_too_few_events():
    from bfrf.step8_gate import gate; from bfrf.step8_synthetic import make_world
    X, y = make_world("B", 300, seed=1); g = gate(X, y); assert not g["checks"]["enough_events"] and g["rung"] == "logistic_totals"
def test_gate_spiking_only_if_it_beats_the_rung_below():
    from bfrf.step8_gate import gate; from bfrf.step8_synthetic import make_world
    X, y = make_world("B", 6000, seed=100); n = len(y); a, b = int(.6 * n), int(.8 * n)
    bad = gate(X, y, spiking_val_pred=np.full(b - a, y[:a].mean())); assert bad["rung"] == "logistic_temporal_features"
    oracle = gate(X, y, spiking_val_pred=np.where(y[a:b] == 1, .9, .1)); assert oracle["rung"] == "spiking"   # a model that (impossibly) knows the answer
def test_cost_split_moves_effort_but_never_the_tier_or_failure_chance():
    cs = "0.05,0.25,0.35,0.85,1"; e2 = Engine(cost_split=cs); a, b = eng.predict([0]), e2.predict([0])
    assert a["q"] == b["q"] and a["tier"] == b["tier"] and a["risk_score"] != b["risk_score"] and b["effort_source"] == "your cost split"
    assert a["effort_source"] == "the default time-based pattern" and abs(b["risk_score"] - 100 * b["q"] * b["effort_if_fail"]) < 1e-9
    heavy_late = Engine(cost_split="0,0,0,0.1,1").predict([0]); heavy_early = Engine(cost_split="0.5,0.8,0.9,0.97,1").predict([0])
    assert heavy_early["risk_score"] > heavy_late["risk_score"] and heavy_early["tier"] == heavy_late["tier"]
def test_bad_cost_split_is_refused_in_plain_words():
    for bad in ("0.1,0.2", "0.5,0.4,0.6,0.7,0.8", "0,0,0,0,1.5", "0.1,0.2,0.3,0.4,0.5,0.6,1"):
        try: Engine(cost_split=bad); assert False, bad
        except ValueError as e: assert "cost split" in str(e)
def test_tier_follows_failure_chance_only_and_band_text_is_in_headline():
    from bfrf.step2_5_engine import TIER_EDGES; F = _F(); t = render(F)
    for q, lab in ((0.01, "Low"), (0.07, "Medium"), (0.12, "High"), (0.30, "Critical")):
        assert ["Low", "Medium", "High", "Critical"][int(np.searchsorted(TIER_EDGES, q, side="right"))] == lab
    assert F["tier_band"] in t.split("\n")[0] and verify(t, F) == []
def test_first_provider_launch_carries_the_underestimate_note():
    F0 = facts(eng.predict([], 0), [], []); F1 = facts(eng.predict([0, 1], 12), [0, 1], [])
    assert "no earlier launches" in render(F0) and "no earlier launches" not in render(F1) and verify(render(F0), F0) == []
def test_decision_break_even_flips_the_recommendation_and_zero_payload_means_fly_directly():
    from bfrf.step7_decision import Advisor, recommend, break_even
    from bfrf.step7_campaign import simulate
    adv = Advisor(eng, [], 0); res = [simulate(eng, [], p, n_sims=4000, provider_launches=0) for p in ("C", "TC")]
    be = break_even(res[0], res[1]); assert be is not None and be > 0
    assert recommend(res, 0.0)["best"] == "C" and recommend(res, be * 0.9)["best"] == "C" and recommend(res, be * 1.1)["best"] == "TC"
def test_feedback_loop_moves_the_estimate_the_right_way():
    from bfrf.step7_decision import Advisor
    a, b = Advisor(eng, [0], 1), Advisor(eng, [0], 1); qa = a.observe(False)["q"]; qb = b.observe(True)["q"]
    assert qb > qa and a.pl == 2 and a.lineage == [0, 0] and b.lineage == [0, 1]
if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"): v(); print("ok", k)


def test_factfulness_checks_never_change_the_numbers_and_every_number_is_traceable():
    from bfrf.step6_explain import facts, render, verify
    eng = Engine(); pred = eng.predict([0], 1); Fa = facts(pred, [0], [], [], eng=eng); Fb = facts(pred, [0], [], [])
    assert {k: v for k, v in Fa.items() if k != "checks"} == {k: v for k, v in Fb.items() if k != "checks"}   # same failure chance, tier, effort
    assert Fb["checks"] is None and Fa["checks"]["context"]
    assert verify(render(Fa), Fa) == []


def test_checks_warn_on_short_records_and_thin_levels_and_stay_quiet_on_long_ones():
    from bfrf.step6_checks import run_checks
    eng = Engine(); short = run_checks(eng, eng.predict([0], 1), 1); longr = run_checks(eng, eng.predict([0] * 30, 300), 30)
    assert any("earlier flight" in w for w in short["watch"]) and not any("earlier flight" in w for w in longr["watch"])
    first = run_checks(eng, eng.predict([], 0), 0); assert any("provider level 1" in w for w in first["watch"])   # level 1 is thin
    assert first["safe_pct"] + first["fail_pct"] == 100


def test_checks_flag_a_chance_close_to_a_tier_line():
    from bfrf.step6_checks import run_checks
    from bfrf.step2_5_engine import TIER_EDGES
    eng = Engine(); pred = eng.predict([], 7); pred = dict(pred, q=TIER_EDGES[2] + 0.002); assert any("close call" in w for w in run_checks(eng, pred, 0)["watch"])

def test_five_episodes_fold_the_raw_labels_and_keep_the_average_effort():
    from bfrf import EPISODES, fold
    assert EPISODES == ["E1", "E2", "E3", "E4", "E5"] and fold("E0|E1") == ("E1",) and fold("E5|E6") == ("E5",) and fold("E3|E4") == ("E3", "E4")
    assert len(fold("E0|E1|E2|E3|E4|E5|E6")) == 5 == K        # 'could be any episode' stays uninformative and is left out of the profile fit
    assert abs(eng.pi.sum() - 1) < 1e-9 and len(eng.pi) == 5 and abs(float((eng.pi * eng.w).sum()) - 0.4346) < 2e-3   # same average effort as the seven-episode version
