"""Run v15 summary commands (gate2/when/snapfit) on the real results but write their JSON into the
scratchpad (preview only; the real summary/ directory is untouched)."""
import argparse, sys, pathlib
sys.path.insert(0, "/Users/yaniszaim/deephedging moveable prototypes/v15")
import v15  # noqa: E402
OUT = pathlib.Path("/private/tmp/claude-502/-Users-yaniszaim-deephedging-moveable-prototypes/50b106e6-2be6-4a4d-a75d-db6636ae1feb/scratchpad/preview")
_orig = v15.repro.write_json
v15.repro.write_json = lambda path, obj: _orig(OUT / pathlib.Path(path).name, obj)
cmd = sys.argv[1]
if cmd == "gate2":
    v15.cmd_gate2(argparse.Namespace(set=sys.argv[2], kstar=sys.argv[3], step=sys.argv[4],
                                  compare=(sys.argv[5] if len(sys.argv) > 5 else None),
                                  tag=(sys.argv[6] if len(sys.argv) > 6 else "")))
elif cmd == "when":
    v15.cmd_when(argparse.Namespace(set=sys.argv[2], step=sys.argv[3]))
elif cmd == "snapfit":
    v15.cmd_snapfit(argparse.Namespace(set=sys.argv[2], step=sys.argv[3]))
