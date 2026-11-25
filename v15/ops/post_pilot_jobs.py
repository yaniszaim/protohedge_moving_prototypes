"""Job lines to queue once the pilot has chosen s (STAGE_LOG 2026-11-13 22:45, 2026-11-14 01:10, 01:55).

usage: python post_pilot_jobs.py <s> <block>
blocks:
  bs2b     Stage 2b BS at K*=50 (v15.py jobs --stage 2b), each moving arm followed by its mechanism readout
  bs3      Stage 3 BS (K=10, 30, 100; plain and MLP; 3 replicates) + W4 BS (moving random K=30 x3)
  svw4     W4 SV: moving random K=100 x3 (needs the SV banks)
Names already in jobs.txt are skipped.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path("/Users/yaniszaim/deephedging moveable prototypes/v15")
sys.path.insert(0, str(HERE))
import v15  # noqa: E402

JOBS = HERE.parent / ".deephedging_real_runs" / "v15" / "queue" / "jobs.txt"
PY = v15.PY
CD = f'cd "{HERE}" && '


def mech_line(arm: v15.Arm, after: str) -> str:
    kw = dict(env=arm.env, rep=arm.rep, layer=arm.layer, placement=arm.placement, k=arm.k,
              moving=arm.moving, step=(f"{arm.step:g}" if arm.moving else None), null=arm.null, fresh=arm.fresh)
    return "\t".join([f"mech-{arm.env}-{arm.rep}-{arm.arm_id}", after, v15._cmd("diagnose-arm", **kw)])


def parse_arm(name: str) -> v15.Arm | None:
    # arm-<env>-<rep>-<layer>-<placement>-k<K>-(fix|mov-s<s>)[-null][-fresh]
    parts = name.split("-")
    if parts[0] != "arm":
        return None
    env, rep, layer, plc, k = parts[1], parts[2], parts[3], parts[4], int(parts[5][1:])
    rest = parts[6:]
    moving = rest[0] == "mov"
    step = float(rest[1][1:]) if moving else 1.0
    return v15.Arm(env, rep, layer, plc, k, moving, step, "null" in rest, "fresh" in rest)


def with_mech(lines):
    out = []
    for l in lines:
        out.append(l)
        name = l.split("\t", 1)[0]
        arm = parse_arm(name)
        if arm is not None and not arm.null:
            out.append(mech_line(arm, name))
    return out


def main():
    s, block = float(sys.argv[1]), sys.argv[2]
    existing = {l.split("\t", 1)[0] for l in JOBS.read_text().splitlines() if l.strip() and not l.startswith("#")}
    if block == "bs2b":
        lines = subprocess.run([PY, "v15.py", "jobs", "--stage", "2b", "--kstar", "bs:50", "--step", f"{s:g}", "--envs", "bs"],
                               cwd=HERE, capture_output=True, text=True, check=True).stdout.splitlines()
        lines = with_mech(lines)
    elif block == "bs3":
        lines = subprocess.run([PY, "v15.py", "jobs", "--stage", "3", "--kstar", "bs:50", "--step", f"{s:g}", "--envs", "bs"],
                               cwd=HERE, capture_output=True, text=True, check=True).stdout.splitlines()
        lines += [v15.arm_job(v15.Arm("bs", rep, "plain", "random", 30, True, s), "3", "-") for rep in ("paper", "r1", "r2")]
        lines = with_mech(lines)
    elif block == "svw4":
        lines = [v15.arm_job(v15.Arm("sv", rep, "plain", "random", 100, True, s), "3", f"banks-sv-{rep}")
                 for rep in ("paper", "r1", "r2")]
        lines = with_mech(lines)
    elif block in ("sv2b", "sv3"):                 # usage: post_pilot_jobs.py <s> sv2b|sv3 <K*_SV>
        K = int(sys.argv[3])
        stage = "2b" if block == "sv2b" else "3"
        lines = subprocess.run([PY, "v15.py", "jobs", "--stage", stage, "--kstar", f"sv:{K}", "--step", f"{s:g}", "--envs", "sv"],
                               cwd=HERE, capture_output=True, text=True, check=True).stdout.splitlines()
        if block == "sv3":                         # Stage 3 lines carry no bank dependency; the SV r1/r2 banks
            fixed = []                             # are built by banks-sv-<rep>
            for l in lines:
                name, dep, cmd = l.split("\t", 2)
                rep = name.split("-")[2]
                fixed.append("\t".join([name, f"banks-sv-{rep}" if dep == "-" else dep, cmd]))
            lines = fixed
        lines = with_mech(lines)
    else:
        raise SystemExit("unknown block")
    for l in lines:
        if l.split("\t", 1)[0] not in existing:
            print(l)


if __name__ == "__main__":
    main()
