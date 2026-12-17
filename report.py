#!/usr/bin/env python3
"""Summarise results/*.json. Quality is compared pairwise on the same questions."""
import json, math, statistics
from bench import CFG, ROOT

data = {s["name"]: json.loads(p.read_text()) for s in CFG["setups"]
        if (p := ROOT / "results" / f"{s['name']}.json").exists()}
if not data:
    raise SystemExit("no results yet")


def mcnemar(a, b):
    """Exact two-sided test on questions where the two setups disagree."""
    right = {q["id"]: q["ok"] for q in a}
    won = sum(q["ok"] and not right[q["id"]] for q in b)
    lost = sum(right[q["id"]] and not q["ok"] for q in b)
    n = won + lost
    p = min(1, 2 * sum(math.comb(n, k) for k in range(min(won, lost) + 1)) / 2 ** n) if n else 1
    return won, lost, p


levels = CFG["speed"]["concurrency"]
print("| Setup | " + " | ".join(f"{c} clients, tok/s" for c in levels) + " | TTFT at max, s | VRAM loaded, GiB |")
print("|---" * (len(levels) + 3) + "|")
for name, d in data.items():
    if "speed" not in d:
        continue
    med = lambda c, k: statistics.median(r[k] for r in d["speed"] if r["clients"] == c)
    print(f"| {name} | " + " | ".join(f"{med(c, 'total_tok_s'):.0f}" for c in levels)
          + f" | {med(levels[-1], 'ttft_s'):.1f} | {d['vram_loaded_mib'] / 1024:.1f} |")
    bad = sum(r["short_outputs"] for r in d["speed"])
    if bad:
        print(f"  WARNING {name}: {bad} outputs were shorter than requested")

ref = next(iter(data))
print(f"\n| Setup | MMLU-Pro subset | no answer | cut off | vs {ref}: won / lost, p | Recall |\n|---|---|---|---|---|---|")
for name, d in data.items():
    q, r = d["quality"], d.get("recall", [])
    won, lost, p = mcnemar(data[ref]["quality"], q)
    print(f"| {name} | {100 * sum(x['ok'] for x in q) / len(q):.1f}% | {sum(x['got'] is None for x in q)} | "
          f"{sum(x['cut'] for x in q)} | {won} / {lost}, {p:.2f} | {sum(x['hits'] for x in r)}/{sum(x['facts'] for x in r)} |")
