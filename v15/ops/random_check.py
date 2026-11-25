"""Gate 1 random-placement check (STAGE_LOG 2026-11-13 13:05): plain layer, fixed arms, development set;
mean paired utility difference random minus k-means at the K where random was run; stop if within +-m.
usage: random_check.py <env> <K>"""
import sys
import numpy as np
sys.path.insert(0, "/Users/yaniszaim/deephedging moveable prototypes/v15")
import v15  # noqa: E402

env, K = sys.argv[1], int(sys.argv[2])
rows = v15.load_rows("dev")
ix = v15._index(rows)
m = v15.M_REL * abs(float(np.mean([r["dh"] for r in rows if r["env"] == env])))
d = {}
for rep in v15.repro.REPLICATES:
    a = v15._standard(ix, env, rep, "plain", K, "random")
    b = v15._standard(ix, env, rep, "plain", K, "kmeans")
    if a is not None and b is not None:
        d[rep] = a["ph"] - b["ph"]
        print(f"{rep}: random {100 * a['rel_gap']:+.2f}%  k-means {100 * b['rel_gap']:+.2f}%  "
              f"difference {d[rep]:+.6f} ({d[rep] / m:+.1f} m)")
x = np.array(list(d.values()))
if len(x):
    print(f"n={len(x)} mean {x.mean():+.6f} = {x.mean() / m:+.1f} m (m = {m:.6f}); "
          f"within +-m: {bool(abs(x.mean()) <= m)} -> {'STOP' if abs(x.mean()) <= m else 'continue'}")
