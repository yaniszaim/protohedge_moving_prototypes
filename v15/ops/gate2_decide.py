"""Gate 2 decision, written before the Gate 2 data exist (2026-11-15). It applies the registered rules
mechanically and adds none of its own:

  Gate 2 (plan section 5): gate2_pass per world, from `v15.py gate2 --set dev --kstar bs:50,sv:50 --step 0.1`.
  K=30 block (STAGE_LOG 2026-11-14 17:43): the moving plain k-means K=30 arm meets the Gate 2 criteria
      against its fixed twin, read from `gate2 --set dev --kstar bs:30 --step 0.1 --compare
      kmeans:100,random:30,kmeans:50 --tag _k30`. The rule names the plain arm; this script reads the
      plain record (primary_met and snapped retention >= 0.5) and warns if gate2_pass says otherwise
      (that can only happen if MLP K=30 moving arms exist by then).
  SR (STAGE_LOG 2026-11-15 00:14): primary_met of `v15.py snapfit --set dev --step 0.1` per block
      (BS K=50, SV K=50, BS K=30).
  Stage 4 at K* runs if Gate 2 passes in a world or SR holds at K* in a world (00:14); then both worlds,
      the plan's arms and fixed random K* (00:03), the K=30 block if it qualifies, --snap for every
      running block whose SR holds, and SV K=500 if its condition holds (20:38; moving plain k-means
      K=50, paper and r1-r4, mean development gap no worse than -1% of abs(U_DH), U_DH as in m).
  Otherwise, if the K=30 block qualifies: `--block30 only` (+ --snap bs:30 if SR(BS K=30)).
  Otherwise: no Stage 4.

usage: gate2_decide.py --names FILE       list the missing decision inputs' queue job names and stop
       gate2_decide.py --preview          JSON into scratchpad/preview; missing inputs listed, not fatal
       gate2_decide.py                    official: refuses unless every decision input exists; writes summary/
       gate2_decide.py --apply            official, then puts the Stage 4 lines at the front of the queue
"""
import argparse
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

V15DIR = Path("/Users/yaniszaim/deephedging moveable prototypes/v15")
sys.path.insert(0, str(V15DIR))
import v15  # noqa: E402

PY = "/opt/anaconda3/envs/ph_tf213/bin/python"
SCR = Path("/private/tmp/claude-502/-Users-yaniszaim-deephedging-moveable-prototypes/"
           "50b106e6-2be6-4a4d-a75d-db6636ae1feb/scratchpad")
PREVIEW = SCR / "preview"
Q = v15.ROOT / "queue"
KSTAR, STEP = {"bs": 50, "sv": 50}, 0.1
REPS, DEV3 = list(v15.repro.REPLICATES), ["paper", "r1", "r2"]
K30 = dict(kstar="bs:30", compare="kmeans:100,random:30,kmeans:50", tag="_k30")
SNAP_BLOCKS = [("bs", 50, REPS), ("sv", 50, REPS), ("bs", 30, DEV3)]


def mv_key(env, rep, layer, k):
    return (env, rep, layer, "kmeans", k, True, STEP, False, False)


def job(env, rep, layer, plc, k, moving=False, null=False):
    return f"arm-{env}-{rep}-" + v15.Arm(env, rep, layer, plc, k, moving, STEP if moving else 1.0, null).arm_id


def missing_inputs(ix):
    """(decision inputs, reported-only inputs) still missing, as (label, queue job name) pairs."""
    dec, rep_only = [], []
    for env, K in KSTAR.items():
        for rep in REPS:
            need = [("fixed plain K*", v15._twin(ix, env, rep, "plain", K), job(env, rep, "plain", "kmeans", K)),
                    ("moving plain K*", ix.get(mv_key(env, rep, "plain", K)), job(env, rep, "plain", "kmeans", K, True)),
                    ("fixed plain 2K*", v15._standard(ix, env, rep, "plain", 2 * K), job(env, rep, "plain", "kmeans", 2 * K)),
                    ("fixed mlp K*", v15._twin(ix, env, rep, "mlp", K), job(env, rep, "mlp", "kmeans", K)),
                    ("moving mlp K*", ix.get(mv_key(env, rep, "mlp", K)), job(env, rep, "mlp", "kmeans", K, True)),
                    ("seed null", ix.get((env, rep, "plain", "kmeans", K, False, 1.0, True, False)),
                     job(env, rep, "plain", "kmeans", K, null=True))]
            dec += [(f"{env} {rep}: {n}", j) for n, r, j in need if r is None]
    for rep in DEV3:
        need = [("fixed plain K=30", v15._twin(ix, "bs", rep, "plain", 30), job("bs", rep, "plain", "kmeans", 30)),
                ("moving plain K=30", ix.get(mv_key("bs", rep, "plain", 30)), job("bs", rep, "plain", "kmeans", 30, True))]
        dec += [(f"bs {rep}: {n} (K=30 rule)", j) for n, r, j in need if r is None]
        need = [("fixed random K=30", v15._standard(ix, "bs", rep, "plain", 30, "random"), job("bs", rep, "plain", "random", 30)),
                ("fixed plain K=100", v15._standard(ix, "bs", rep, "plain", 100), job("bs", rep, "plain", "kmeans", 100))]
        rep_only += [(f"bs {rep}: {n} (K=30 comparator, reported only)", j) for n, r, j in need if r is None]
    for env, K, reps in SNAP_BLOCKS:
        for rep in reps:
            if v15._standard(ix, env, rep, "plain", K, "snap") is None:
                dec.append((f"{env} {rep}: snap-refit K={K} (SR rule)", job(env, rep, "plain", "snap", K)))
    return dec, rep_only


def _official(cmd, out):
    if out.exists():                                        # keep any earlier record
        shutil.copy2(out, out.with_name(out.stem + "_prev-" + datetime.now().strftime("%Y%m%d-%H%M%S") + ".json"))
    subprocess.run([PY, "v15.py"] + cmd, cwd=V15DIR, check=True, stdout=subprocess.DEVNULL)
    return json.load(open(out))


def _preview(fn, ns, name):
    orig = v15.repro.write_json
    v15.repro.write_json = lambda path, obj: orig(PREVIEW / Path(path).name, obj)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn(ns)
    finally:
        v15.repro.write_json = orig
    return json.load(open(PREVIEW / name))


def gate2(kstar, compare=None, tag="", preview=True):
    name = f"gate2_dev{tag}.json"
    if preview:
        return _preview(v15.cmd_gate2, argparse.Namespace(set="dev", kstar=kstar, step=str(STEP), compare=compare,
                                                          tag=tag), name)
    cmd = ["gate2", "--set", "dev", "--kstar", kstar, "--step", str(STEP)]
    cmd += (["--compare", compare] if compare else []) + (["--tag", tag] if tag else [])
    return _official(cmd, v15.ROOT / "summary" / name)


def snapfit(preview=True):
    if preview:
        return _preview(v15.cmd_snapfit, argparse.Namespace(set="dev", step=str(STEP)), "snapfit_dev.json")
    return _official(["snapfit", "--set", "dev", "--step", str(STEP)], v15.ROOT / "summary" / "snapfit_dev.json")


def show(world, rec):
    for L in ("plain", "mlp"):
        r = rec.get(L)
        if not r:
            continue
        B = r["B"]
        print(f"  {world} {L}: n={B['n']} B {B.get('over_m', float('nan')):+.2f} m, lower90 "
              f"{B.get('lower90', float('nan')) / r['m']:+.2f} m, positive {B.get('n_positive')}/{B['n']}; "
              f"0.25G = {0.25 * r['fixed_gap_mean'] / r['m']:.2f} m; retention {r['snapped_retention']:.2f}; "
              f"primary {r['primary_met']}; stop bound {r['stop_bound']}")
    print(f"  {world}: gate2_pass {rec.get('gate2_pass')}, stop_movement_claims {rec.get('stop_movement_claims')}")


def queue_front(lines):
    """Insert the Stage 4 lines just before the first pending arm- line (reorder_named convention)."""
    jobs = Q / "jobs.txt"
    raw = jobs.read_text().splitlines()
    name = lambda l: l.split("\t", 1)[0]
    seen = {p.split()[3] for p in (Q / "status.txt").read_text().splitlines() if len(p.split()) >= 4}
    is_job = lambda l: l.strip() and not l.startswith("#")
    names = {name(l) for l in raw if is_job(l)}
    clash = names & {name(l) for l in lines}
    if clash:
        raise SystemExit(f"already in jobs.txt: {sorted(clash)[:5]}")
    i = next(j for j, l in enumerate(raw) if is_job(l) and name(l) not in seen and name(l).startswith("arm-"))
    new = raw[:i] + lines + raw[i:]
    assert sorted(new) == sorted(raw + lines)
    bak = jobs.with_name("jobs.txt.bak-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    shutil.copy2(jobs, bak)
    tmp = jobs.with_name("jobs.txt.tmp")
    tmp.write_text("\n".join(new) + "\n")
    os.replace(tmp, jobs)
    print(f"queued {len(lines)} Stage 4 lines before {name(raw[i])}; {len(raw)} -> {len(new)} lines; backup {bak.name}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--preview", action="store_true")
    a.add_argument("--apply", action="store_true")
    a.add_argument("--names", default=None, help="write the missing decision inputs' job names to this file and stop")
    a = a.parse_args()
    if a.preview and a.apply:
        raise SystemExit("--apply needs the official run")
    rows = v15.load_rows("dev")
    ix = v15._index(rows)
    miss, miss_rep = missing_inputs(ix)
    print(f"missing decision inputs: {len(miss)}; missing reported-only inputs: {len(miss_rep)}")
    for lab, j in miss + miss_rep:
        print(f"  - {lab}  [{j}]")
    if a.names:
        Path(a.names).write_text("".join(j + "\n" for _, j in miss))
        print("decision-input job names written to", a.names)
        return
    if miss and not a.preview:
        raise SystemExit("refusing the official decision: decision inputs missing")
    g = gate2("bs:50,sv:50", preview=a.preview)
    g30 = gate2(K30["kstar"], K30["compare"], K30["tag"], preview=a.preview)
    sf = snapfit(preview=a.preview)
    print("Gate 2 at K* (development set):")
    for env in ("bs", "sv"):
        show(env, g["worlds"].get(env, {}))
    print("K=30 block (BS):")
    w30 = g30["worlds"].get("bs", {})
    show("bs K=30", w30)
    p30 = w30.get("plain")
    block30 = bool(p30 and p30["primary_met"] and p30["snapped_retention"] >= 0.5)
    if p30 and block30 != bool(w30.get("gate2_pass")):
        print("  WARNING: gate2_pass differs from the plain record (MLP K=30 arms present); the rule names the plain arm")
    if p30:
        for key in ("vs_fixed_kmeans_k100", "vs_fixed_kmeans_k50", "vs_fixed_random_k30"):
            for ro in ("raw", "snapped"):
                st = p30.get(f"{key}_{ro}", {})
                if st.get("n"):
                    print(f"    {key} {ro}: n={st['n']} {st['over_m']:+.2f} m, lower90 {st['lower90'] / p30['m']:+.2f} m, "
                          f"non-inferior {st['non_inferior']}, superior {st['superior']}")
    print("Snap-and-refit (SR rule):")
    SR = {}
    for env, K, _ in SNAP_BLOCKS:
        c = sf["conditions"].get(f"{env} K={K}")
        SR[(env, K)] = bool(c and c["primary_met"])
        if c:
            R = c["R"]
            print(f"  {env} K={K}: n={R['n']} R {R['over_m']:+.2f} m, lower90 {R.get('lower90', float('nan')) / c['m']:+.2f} m, "
                  f"positive {R['n_positive']}/{R['n']}; refit retention {c['refit_retention']:.2f}; SR {SR[(env, K)]}")
        else:
            print(f"  {env} K={K}: no snap-refit arms; SR False")
    passed = [e for e in ("bs", "sv") if g["worlds"].get(e, {}).get("gate2_pass")]
    sr_k = [e for e in ("bs", "sv") if SR[(e, KSTAR[e])]]
    run_kstar = bool(passed or sr_k)
    sv_dh = float(np.mean([r["dh"] for r in rows if r["env"] == "sv"]))
    gaps = {rep: ix[mv_key("sv", rep, "plain", 50)]["gap"] for rep in REPS if mv_key("sv", rep, "plain", 50) in ix}
    sv500_cond = len(gaps) == len(REPS) and float(np.mean(list(gaps.values()))) >= -0.01 * abs(sv_dh)
    if gaps:
        print(f"SV K=500 rule: moving K=50 mean gap {np.mean(list(gaps.values())) / abs(sv_dh):+.3%} of abs(U_DH) "
              f"(n={len(gaps)}; threshold -1.000%) -> condition {'holds' if sv500_cond else 'fails'}")
    if run_kstar:
        snap = [f"{e}:{KSTAR[e]}" for e in sr_k] + (["bs:30"] if block30 and SR[("bs", 30)] else [])
        flags = ["--kstar", "bs:50,sv:50", "--step", "0.1", "--random-kstar"]
        flags += (["--block30", "add"] if block30 else []) + (["--sv-k500"] if sv500_cond else [])
        flags += (["--snap", ",".join(snap)] if snap else [])
        verdict = (f"Stage 4 at K*: Gate 2 passes in {passed or 'no world'}; SR at K* holds in {sr_k or 'no world'}")
    elif block30:
        flags = ["--kstar", "bs:50", "--step", "0.1", "--block30", "only"]
        flags += (["--snap", "bs:30"] if SR[("bs", 30)] else [])
        verdict = "Gate 2 fails and SR fails at K* in both worlds; the K=30 block qualifies (BS-only Stage 4)"
    else:
        flags, verdict = None, "Gate 2 and SR fail at K* in both worlds and the K=30 block does not qualify: no Stage 4"
    print(("PREVIEW (not a decision): " if a.preview else "DECISION: ") + verdict)
    if flags is None:
        return
    print("Stage 4 command: v15.py jobs --stage 4 " + " ".join(flags))
    out = subprocess.run([PY, "v15.py", "jobs", "--stage", "4"] + flags, cwd=V15DIR, check=True,
                         capture_output=True, text=True).stdout
    lines = [l for l in out.splitlines() if l.strip()]
    print(f"  {len(lines)} lines: {sum(l.startswith('dh-') for l in lines)} DH fits, "
          f"{sum(l.startswith(('banks4-', 'snapbank4-')) for l in lines)} bank jobs, "
          f"{sum(l.startswith('arm-') for l in lines)} arm fits")
    (SCR / ("stage4_decided.txt" if not a.preview else "stage4_preview_decide.txt")).write_text(out)
    print("Stage 4 analysis, once complete:")
    if run_kstar:
        print("  v15.py gate2 --set confirm --kstar bs:50,sv:50 --step 0.1")
        print("  v15.py gate2 --set confirm --kstar bs:50,sv:50 --step 0.1 --compare random:50 --tag _rand")
    if block30:
        print("  v15.py gate2 --set confirm --kstar bs:30 --step 0.1 --compare kmeans:100,random:30,kmeans:50 --tag _k30")
    if run_kstar and sv500_cond:
        print("  v15.py gate2 --set confirm --kstar sv:50 --step 0.1 --compare kmeans:500 --tag _sv500")
    if "--snap" in flags:
        print("  v15.py snapfit --set confirm --step 0.1")
    if a.apply:
        queue_front(lines)


if __name__ == "__main__":
    main()
