#!/usr/bin/env python3
# Decompose draft/verify/accept time + candidate/accepted counts across
# n=1,2,3,4,6,8,9 (decode-once, bit-exact), then compute a theoretical
# upper bound for Tree MTP: is the bottleneck "draft accuracy" (tree would
# help) or "verification bandwidth" (tree would hurt)?
import json, os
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

def rounds_for(config_name):
    path = os.path.join(OUT_DIR, f"{config_name}_rounds.jsonl")
    if not os.path.exists(path):
        return []
    return [r for r in load(path) if r["round"] >= 0]

# ---------- 1. verify_ms as a function of batch size B (pooled across all n, "new"=decode-once) ----------
verify_by_B = defaultdict(list)
for n in [1, 2, 3, 4, 6, 8, 9]:
    for r in rounds_for(f"n{n}_new"):
        if r["phase"] == "verify":
            verify_by_B[r["n1"]].append(r["ms"])

print("=== Empirical verify cost C(B): avg ms per verify call, by actual batch size B ===")
print(f"{'B':>3} {'count':>6} {'avg_ms':>8} {'marginal_ms_vs_B-1':>20}")
Bs = sorted(verify_by_B)
prev_avg = None
C = {}
for B in Bs:
    vals = verify_by_B[B]
    avg = sum(vals) / len(vals)
    C[B] = avg
    marg = f"{avg - prev_avg:+.3f}" if prev_avg is not None and (B-1) in C else "n/a"
    print(f"{B:>3} {len(vals):>6} {avg:>8.3f} {marg:>20}")
    prev_avg = avg
print()

# ---------- 2. draft_ms as a function of n ----------
print("=== Empirical draft cost D(n): avg ms per draft call, by n (n_draft offered) ===")
for n in [1, 2, 3, 4, 6, 8, 9]:
    drafts = [r["ms"] for r in rounds_for(f"n{n}_new") if r["phase"] == "draft"]
    if drafts:
        print(f"n={n:<2} avg_draft_ms={sum(drafts)/len(drafts):.3f} (count={len(drafts)})")
print()

# ---------- 3. Acceptance survival curve S(k) = P(accepted >= k), from n=9 (deepest offered) ----------
accepts_n9 = [r["n2"] for r in rounds_for("n9_new") if r["phase"] == "accept"]
N = len(accepts_n9)
print(f"=== Acceptance survival curve S(k) = P(accepted >= k), from n=9 data (N={N} rounds) ===")
S = {0: 1.0}
for k in range(1, 10):
    S[k] = sum(1 for a in accepts_n9 if a >= k) / N
p = {}
print(f"{'k':>3} {'S(k)':>8} {'p_k=S(k)/S(k-1)':>18} {'1-p_k (reject prob)':>22}")
for k in range(1, 10):
    p[k] = S[k] / S[k-1] if S[k-1] > 0 else 0.0
    print(f"{k:>3} {S[k]:>8.4f} {p[k]:>18.4f} {1-p[k]:>22.4f}")
print()

# ---------- 4. Linear-extend value vs upper-bound branch-rescue value ----------
print("=== Marginal value: extend chain to n+1 (S(n+1)) vs upper-bound branch-rescue at position k<=n (S(k-1)*(1-p_k)) ===")
print("    (branch-rescue upper bound assumes the 2nd candidate succeeds with probability 1 whenever the 1st is rejected -- the most generous possible assumption for tree MTP)")
for n in range(1, 9):
    extend_value = S.get(n+1, 0.0)
    best_branch_k, best_branch_value = None, -1.0
    for k in range(1, n+1):
        v = S[k-1] * (1 - p[k])
        if v > best_branch_value:
            best_branch_value = v
            best_branch_k = k
    verdict = "EXTEND wins" if extend_value >= best_branch_value else f"branch@{best_branch_k} wins (upper bound)"
    print(f"n={n}: extend->n+1 value={extend_value:.4f}   best upper-bound branch value={best_branch_value:.4f} (at k={best_branch_k})   -> {verdict}")
print()

# ---------- 5. Throughput model: linear MTP measured vs tree MTP theoretical ceiling ----------
print("=== Throughput: measured linear MTP vs theoretical tree-MTP ceiling (same total verify batch size) ===")
print("    For a fixed extra verify-batch budget of +1 column beyond n candidates, tree's OWN upper bound")
print("    (100% rescue) can never exceed extending the chain, per section 4 above whenever S(n+1) >= best-branch.")
print("    So report where (if anywhere) branching's upper bound exceeds extension, across the full n=1..8 range.")
any_branch_wins = False
for n in range(1, 9):
    extend_value = S.get(n+1, 0.0)
    best_branch_value = max(S[k-1]*(1-p[k]) for k in range(1, n+1))
    if best_branch_value > extend_value:
        any_branch_wins = True
print(f"Does branching's upper bound EVER exceed linear extension, for any n in 1..8? {any_branch_wins}")

# ---------- 6. Break-even rescue probability needed for tree to beat current best (n=2) ----------
print()
print("=== Break-even analysis: what P(rescue) would a hedge branch need, to match n=2's cost efficiency? ===")
print("    (100% rescue is unrealistic -- this instead asks 'how good would it have to be', a testable target)")

def round_stats(config_name):
    accepts = [r["n2"] for r in rounds_for(config_name) if r["phase"] == "accept"]
    drafts_ms = [r["ms"] for r in rounds_for(config_name) if r["phase"] == "draft"]
    verify_ms = [r["ms"] for r in rounds_for(config_name) if r["phase"] == "verify"]
    accept_ms = [r["ms"] for r in rounds_for(config_name) if r["phase"] == "accept"]
    n_rounds = len(accepts)
    A = sum(accepts) / n_rounds
    total_ms = sum(drafts_ms) + sum(verify_ms) + sum(accept_ms)
    return A, total_ms / n_rounds, n_rounds

A2, round_ms_2, nr2 = round_stats("n2_new")
print(f"n=2 (current best): avg accepted/round={A2:.3f}, avg round_ms={round_ms_2:.3f}, cost_per_token={round_ms_2/A2:.4f} ms/token")

for n in [2, 3, 4]:
    marginal_cost = C.get(n+2, None)
    base_cost = C.get(n+1, None)
    if marginal_cost is None or base_cost is None:
        continue
    d_marginal = marginal_cost - base_cost
    breakeven_p = d_marginal * A2 / round_ms_2
    print(f"  hedge branch added on top of n={n} config (verify B: {n+1}->{n+2}, "
          f"marginal_cost={d_marginal:+.3f}ms): needs P(rescue) >= {breakeven_p:.1%} to match n=2's efficiency")
