"""Add `jobs --stage 4 --random-kstar` to v15.py: patch a copy, compile it, then os.replace atomically."""
import os
import py_compile
import shutil
import sys
from datetime import datetime
from pathlib import Path

V = Path("/Users/yaniszaim/deephedging moveable prototypes/v15/v15.py")
S = Path("/private/tmp/claude-502/-Users-yaniszaim-deephedging-moveable-prototypes/50b106e6-2be6-4a4d-a75d-db6636ae1feb/scratchpad")
src = V.read_text()
R = [
    ("            # to SV as the efficiency comparator of moving K*\n",
     "            # to SV as the efficiency comparator of moving K*\n"
     "            # --random-kstar (STAGE_LOG 2026-11-15, fixed random K* comparator): adds fixed plain random K*\n"
     "            # (the better static placement, 2026-11-14 09:05) to every world run at K*\n"),
    ('            sv500 = bool(getattr(args, "sv_k500", False))\n',
     '            sv500 = bool(getattr(args, "sv_k500", False))\n'
     '            randk = bool(getattr(args, "random_kstar", False))\n'),
    ('                add500 = env == "sv" and sv500\n',
     '                add500 = env == "sv" and sv500\n'
     '                addr = randk and block30 != "only"\n'
     '                rks = sorted(({30} if add30 else set()) | ({K} if addr else set()))\n'),
    ('                    if add30:\n'
     '                        ext.append(_cmd("extract", env=env, rep=rep, placement="random", ks="30"))\n',
     '                    if rks:\n'
     '                        ext.append(_cmd("extract", env=env, rep=rep, placement="random", ks=",".join(map(str, rks))))\n'),
    ('                        Arm(env, rep, "plain", "kmeans", 2 * K), Arm(env, rep, "mlp", "kmeans", K)]\n',
     '                        Arm(env, rep, "plain", "kmeans", 2 * K), Arm(env, rep, "mlp", "kmeans", K)]\n'
     '                    if addr:\n'
     '                        arms.append(Arm(env, rep, "plain", "random", K))\n'),
    ('    p.add_argument("--sv-k500", action="store_true", help="jobs --stage 4: add fixed plain k-means K=500 to SV")\n',
     '    p.add_argument("--sv-k500", action="store_true", help="jobs --stage 4: add fixed plain k-means K=500 to SV")\n'
     '    p.add_argument("--random-kstar", action="store_true",\n'
     '                   help="jobs --stage 4: add fixed plain random K* to every world run at K*")\n'),
]
out = src
for old, new in R:
    assert out.count(old) == 1, ("anchor count", out.count(old), old)
    out = out.replace(old, new)
if "--apply" not in sys.argv:
    print("dry run ok; %d replacements" % len(R))
    sys.exit(0)
stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
shutil.copy2(V, S / f"v15.py.bak-{stamp}")
tmp = V.with_name("v15.py.new")
tmp.write_text(out)
py_compile.compile(str(tmp), doraise=True)
os.replace(tmp, V)
print("applied; backup", S / f"v15.py.bak-{stamp}")
