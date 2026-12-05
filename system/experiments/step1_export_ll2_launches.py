#!/usr/bin/env python3
"""Export every previous launch from Launch Library 2 (the API behind Next Spaceflight)
to raw JSON + a flat CSV/XLSX. Resumable: re-run the same command to continue.

Usage:
  python step1_export_ll2_launches.py --dev --max-pages 2          # test on the dev server
  python step1_export_ll2_launches.py                              # full pull, live server
  python step1_export_ll2_launches.py --flatten-only               # rebuild CSV from cached JSON
"""
import argparse, json, os, sys, time
from pathlib import Path

def g(d, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict) or d.get(k) is None:
            return default
        d = d[k]
    return d

def flatten(l):
    rc = g(l, "rocket", "configuration", default={}) or {}
    pad = l.get("pad") or {}
    loc = pad.get("location") or {}
    m = l.get("mission") or {}
    lsp = l.get("launch_service_provider") or {}
    return {
        "id": l.get("id"), "name": l.get("name"), "net": l.get("net"),
        "status": g(l, "status", "name"), "status_abbrev": g(l, "status", "abbrev"),
        "failreason": l.get("failreason"), "launch_attempt_count_year": l.get("orbital_launch_attempt_count_year"),
        "provider": lsp.get("name"), "provider_type": lsp.get("type"), "provider_country": lsp.get("country_code") or g(lsp, "country", default=None),
        "rocket_config": rc.get("full_name") or rc.get("name"), "rocket_family": rc.get("families") if not isinstance(rc.get("families"), list) else ";".join(str(f.get("name")) for f in rc["families"]),
        "rocket_variant": rc.get("variant"), "rocket_manufacturer": g(rc, "manufacturer", "name"),
        "rocket_total_launches": rc.get("total_launch_count"), "rocket_successes": rc.get("successful_launches"),
        "rocket_failures": rc.get("failed_launches"), "rocket_consecutive_successes": rc.get("consecutive_successful_launches"),
        "rocket_length_m": rc.get("length"), "rocket_diameter_m": rc.get("diameter"), "rocket_launch_mass_t": rc.get("launch_mass"),
        "rocket_leo_capacity_kg": rc.get("leo_capacity"), "rocket_gto_capacity_kg": rc.get("gto_capacity"),
        "rocket_thrust_kn": rc.get("to_thrust"), "rocket_reusable": rc.get("reusable"),
        "mission_name": m.get("name"), "mission_type": m.get("type"), "mission_description": m.get("description"),
        "orbit": g(m, "orbit", "name"), "orbit_abbrev": g(m, "orbit", "abbrev"),
        "pad_name": pad.get("name"), "pad_total_launches": pad.get("total_launch_count"),
        "location": loc.get("name"), "location_country": loc.get("country_code"),
        "pad_latitude": pad.get("latitude"), "pad_longitude": pad.get("longitude"),
        "n_payloads_hint": len(l.get("rocket", {}).get("spacecraft_stage", []) or []) if isinstance(l.get("rocket"), dict) else None,
        "launcher_stage_count": len(g(l, "rocket", "launcher_stage", default=[]) or []),
        "rocket_launch_cost_usd": rc.get("launch_cost"), "rocket_min_stage": rc.get("min_stage"), "rocket_max_stage": rc.get("max_stage"),
        "rocket_maiden_flight": rc.get("maiden_flight"), "rocket_active": rc.get("active"),
        "rocket_attempted_landings": rc.get("attempted_landings"), "rocket_successful_landings": rc.get("successful_landings"),
        "program": ";".join(str(p.get("name")) for p in (l.get("program") or [])),
        "agency_attempts": l.get("agency_launch_attempt_count"), "agency_attempts_year": l.get("agency_launch_attempt_count_year"),
        "pad_attempts": l.get("pad_launch_attempt_count"), "pad_turnaround": l.get("pad_turnaround"),
        "orbital_attempts": l.get("orbital_launch_attempt_count"), "holdreason": l.get("holdreason"),
        "n_timeline_events": len(l.get("timeline") or []),
        "timeline_json": json.dumps([{"t": e.get("relative_time"), "e": g(e, "type", "abbrev")} for e in (l.get("timeline") or [])]),
        "launcher_stage_json": json.dumps(g(l, "rocket", "launcher_stage", default=[]) or []),
        "last_updated": l.get("last_updated"),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="ll2_export")
    ap.add_argument("--dev", action="store_true", help="use lldev (static test data)")
    ap.add_argument("--api-version", default="2.2.0", help="check the LL2 docs for current version")
    ap.add_argument("--path", default="launch/previous/", help="e.g. launch/previous/ (v2.2.0); check docs if 404")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--sleep", type=float, default=245, help="seconds between calls (free tier = 15/h -> >=240)")
    ap.add_argument("--max-pages", type=int, default=None)
    ap.add_argument("--since", default=None, help="e.g. 2001-01-01 : only launches on/after this date (uses net__gte; separate cache folder)")
    ap.add_argument("--flatten-only", action="store_true")
    a = ap.parse_args()

    out = Path(a.out); raw = out / ("raw_dev" if a.dev else (f"raw_since_{a.since}" if a.since else "raw")); raw.mkdir(parents=True, exist_ok=True)
    if not a.flatten_only:
        import requests
        host = "lldev.thespacedevs.com" if a.dev else "ll.thespacedevs.com"
        url = f"https://{host}/{a.api_version}/{a.path}"
        offset, pages = 0, 0
        while True:
            f = raw / f"page_{offset:06d}.json"
            if f.exists():
                data = json.loads(f.read_text()); fetched = False
            else:
                params = {"limit": a.limit, "offset": offset, "mode": "detailed", "ordering": "net"}
                if a.since: params["net__gte"] = a.since + "T00:00:00Z"
                try:
                    r = requests.get(url, params=params, timeout=(30, 240),
                                     headers={"User-Agent": "taes-research-export/1.0"})
                except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
                    print(f"network error ({type(e).__name__}); retrying in 120s", flush=True)
                    time.sleep(120); continue
                if r.status_code == 429:
                    wait = int(r.headers.get("Retry-After", 600)) + 5
                    print(f"429 throttled; sleeping {wait}s", flush=True); time.sleep(wait); continue
                if r.status_code == 404:
                    sys.exit(f"404 at {r.url}\nCheck --api-version / --path against the LL2 docs.")
                r.raise_for_status()
                data = r.json(); f.write_text(json.dumps(data)); fetched = True
            total = data.get("count"); n = len(data.get("results", []))
            print(f"offset {offset}: {n} rows (total {total})", flush=True)
            pages += 1; offset += a.limit
            if not data.get("next") or n == 0: break
            if a.max_pages and pages >= a.max_pages: print("max-pages reached"); break
            if fetched: time.sleep(a.sleep)

    import pandas as pd
    rows, seen = [], set()
    for f in sorted(raw.glob("page_*.json")):
        for l in json.loads(f.read_text()).get("results", []):
            if l.get("id") not in seen:
                seen.add(l.get("id")); rows.append(flatten(l))
    df = pd.DataFrame(rows)
    df.to_csv(out / "ll2_launches.csv", index=False)
    df.to_excel(out / "ll2_launches.xlsx", index=False)
    print(f"Wrote {len(df)} launches -> {out/'ll2_launches.csv'} and .xlsx")
    if len(df) and "status" in df: print(df["status"].value_counts())

if __name__ == "__main__":
    main()
