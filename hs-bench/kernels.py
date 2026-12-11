#!/usr/bin/env python3
"""Sum cubecl kernel times per training stage.

Run brush-cli with
  CUBECL_DEBUG_OPTION=profile CUBECL_DEBUG_LOG=<log> HS_PROFILE=<first>:<n>
then: python3 kernels.py <log>
Every HS_PROFILE mark syncs the device, which makes cubecl print one table per
stage. The first table holds everything before the window and is skipped.
"""
import re
import sys
from collections import defaultdict

STAGES = ["forward", "loss", "backward", "optimizer", "stats", "noise"]
DUR = re.compile(r"^([\d.]+)(ns|µs|us|ms|s)$")
UNIT = {"ns": 1e-6, "µs": 1e-3, "us": 1e-3, "ms": 1.0, "s": 1e3}


def tables(lines):
    out, cur = [], None
    for line in lines:
        if line.startswith("| Name"):
            cur = []
            continue
        if cur is None or not line.startswith("| "):
            continue
        parts = [p.strip() for p in line.strip().strip("|").split("|")]
        if parts[0] == "Total":
            out.append(cur)
            cur = None
            continue
        k = next((i for i, p in enumerate(parts) if DUR.match(p)), None)
        if k is None:
            continue
        m = DUR.match(parts[k])
        name = re.sub(r"_[0-9a-f]{8}", "", " ".join(parts[:k]).split("::")[-1])
        cur.append((name, float(m.group(1)) * UNIT[m.group(2)]))
    return out


def main():
    lines = open(sys.argv[1], errors="replace").read().splitlines()
    win = tables(lines)[1:]
    steps = len(win) // len(STAGES)
    if not steps:
        sys.exit("no stage tables found")
    agg = {s: defaultdict(float) for s in STAGES}
    for i, t in enumerate(win[: steps * len(STAGES)]):
        for name, d in t:
            agg[STAGES[i % len(STAGES)]][name] += d
    total = sum(sum(a.values()) for a in agg.values()) / steps
    print(f"kernel GPU time per step ({steps} steps): {total:.1f} ms")
    for s in STAGES:
        print(f"{s:10s} {sum(agg[s].values()) / steps:7.2f} ms")
        for name, d in sorted(agg[s].items(), key=lambda x: -x[1])[:6]:
            if d / steps > 0.3:
                print(f"     {d / steps:7.2f} ms  {name}")


if __name__ == "__main__":
    main()
