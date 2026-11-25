"""List pending queue jobs (never started) in file order, with the state of each dependency."""
import sys
Q = "/Users/yaniszaim/deephedging moveable prototypes/.deephedging_real_runs/v15/queue"
state = {}
for ln in open(f"{Q}/status.txt"):
    p = ln.split()
    if len(p) >= 4:
        state[p[3]] = p[2]  # start / done / FAILED (last wins)
rows = []
for i, ln in enumerate(open(f"{Q}/jobs.txt"), 1):
    parts = ln.rstrip("\n").split("\t")
    if len(parts) < 3:
        continue
    name, deps = parts[0], parts[1]
    if name in state:
        continue
    ds = [] if deps in ("", "-") else deps.split(",")
    dstate = [f"{d}={state.get(d, 'pending')}" for d in ds]
    ready = all(state.get(d) == "done" for d in ds)
    rows.append((i, name, ready, dstate))
show_all = "--all" in sys.argv
for i, name, ready, dstate in rows:
    if show_all or not name.startswith("mech-"):
        print(f"{i:4d} {'READY' if ready else 'wait '} {name}   " + ("" if ready else " ".join(d for d in dstate if not d.endswith('=done'))))
print("pending total:", len(rows), " ready:", sum(r[2] for r in rows), " mech pending:", sum(r[1].startswith('mech-') for r in rows))
