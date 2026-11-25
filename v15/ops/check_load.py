import sys, json, numpy as np
sys.path.insert(0, "/Users/yaniszaim/deephedging moveable prototypes/v15")
import v15
layer = sys.argv[1]
v15.repro.setup(1)
world, _ = v15.repro.build_worlds("bs", "paper", None)
arm = v15.Arm("bs", "paper", layer, "kmeans", 100)
gym = v15.load_arm(arm, world)
test = world.clone(seed=1, samples=5000)
r = v15.repro.run_gym(gym, test)
s0 = v15.repro.rep_dir("paper800", "bs", "paper") / "evaluation" / ("evaluation.json" if layer == "mlp" else "evaluation_ph_plain.json")
ref = json.load(open(s0))["sets"]["paper_test"]["ph"]["mean_utility"]
print(layer, type(gym.agent.proto_layer).__name__, "V15 %.10f  Stage0 %.10f  diff %.2e" % (r["utility"].astype(np.float64).mean(), ref, r["utility"].astype(np.float64).mean() - ref))
