#!/usr/bin/env python3
import json, os, glob
from collections import defaultdict

ROOT = "/tmp/claude-1000/-home-keiji-llama-cpp/2512da1d-6d4f-4752-a7c6-2c66024f8fd0/scratchpad/mtp_experiment"
OUT_DIR = os.path.join(ROOT, "round_accounting")

def load(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def analyze(config_name):
    path = os.path.join(OUT_DIR, f"{config_name}_rounds.jsonl")
    if not os.path.exists(path):
        return None
    rows = [r for r in load(path) if r["round"] >= 0]  # drop prompt-prefill verify lines (round=-1)

    phase_ms = defaultdict(float)
    phase_n = defaultdict(int)
    for r in rows:
        phase_ms[r["phase"]] += r["ms"]
        phase_n[r["phase"]] += 1

    # verify batch-size histogram: n1 on a "verify" row is the actual batch_view.n_tokens
    verify_hist_count = defaultdict(int)
    verify_hist_ms = defaultdict(float)
    for r in rows:
        if r["phase"] == "verify":
            verify_hist_count[r["n1"]] += 1
            verify_hist_ms[r["n1"]] += r["ms"]

    total_ms = sum(phase_ms.values())
    return {
        "phase_ms": dict(phase_ms), "phase_n": dict(phase_n), "total_ms": total_ms,
        "verify_hist_count": dict(verify_hist_count), "verify_hist_ms": dict(verify_hist_ms),
    }

if __name__ == "__main__":
    for n in [1, 2, 3, 4]:
        for suffix in ["old", "new"]:
            cname = f"n{n}_{suffix}"
            res = analyze(cname)
            if not res:
                continue
            print(f"=== {cname} (decode_once={'ON' if suffix=='new' else 'OFF'}) ===")
            print(f"  total rounds: draft={res['phase_n'].get('draft',0)} "
                  f"verify={res['phase_n'].get('verify',0)} accept={res['phase_n'].get('accept',0)}")
            for phase in ["draft", "verify", "accept"]:
                ms = res["phase_ms"].get(phase, 0.0)
                cnt = res["phase_n"].get(phase, 0)
                pct = 100.0 * ms / res["total_ms"] if res["total_ms"] else 0
                avg = ms / cnt if cnt else 0
                print(f"  {phase:<8} total={ms:9.2f}ms ({pct:5.1f}%)  count={cnt:4d}  avg={avg:6.3f}ms/call")
            print(f"  TOTAL    total={res['total_ms']:9.2f}ms")
            print(f"  verify batch-size histogram (n_tokens: count, total_ms, avg_ms):")
            for b in sorted(res["verify_hist_count"]):
                c = res["verify_hist_count"][b]
                ms = res["verify_hist_ms"][b]
                print(f"    B={b:<3d} count={c:<4d} total_ms={ms:9.2f}  avg_ms={ms/c:7.3f}")
            print()

    print("=== old vs new: per-phase total ms delta ===")
    for n in [1, 2, 3, 4]:
        old = analyze(f"n{n}_old")
        new = analyze(f"n{n}_new")
        if not old or not new:
            continue
        print(f"n={n}:")
        for phase in ["draft", "verify", "accept"]:
            o = old["phase_ms"].get(phase, 0.0)
            nw = new["phase_ms"].get(phase, 0.0)
            print(f"  {phase:<8} old={o:9.2f}ms  new={nw:9.2f}ms  delta={nw-o:+8.2f}ms ({100.0*(nw-o)/o if o else 0:+6.1f}%)")
        print(f"  {'TOTAL':<8} old={old['total_ms']:9.2f}ms  new={new['total_ms']:9.2f}ms  "
              f"delta={new['total_ms']-old['total_ms']:+8.2f}ms ({100.0*(new['total_ms']-old['total_ms'])/old['total_ms']:+6.1f}%)")
        print()
