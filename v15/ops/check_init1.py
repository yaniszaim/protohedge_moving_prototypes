import sys, numpy as np
sys.path.insert(0, "/Users/yaniszaim/deephedging moveable prototypes/v15")
import v15
from pathlib import Path
root, layer, moving, null, out = sys.argv[1], sys.argv[2], sys.argv[3] == "1", sys.argv[4] == "1", sys.argv[5]
v15.ROOT = Path(root)
v15.repro.setup(1)
world, _ = v15.repro.build_worlds("bs", "paper", 2000)
arm = v15.Arm("bs", "paper", layer, "kmeans", 10, moving, 1.0, null)
v15.install_layer(layer, moving)
gym = v15.build_gym(arm, v15.bank_path("bs", "paper", "kmeans", 10))
gym(v15.repro.slice_tree(world.tf_data, 0, 64))
L = gym.agent.proto_layer
d = {"actions": L.prototype_actions_unbounded.numpy()}
if layer == "mlp":
    d["mlp0"] = L.pre_mlp.layers[0].kernel.numpy(); d["mlp1"] = L.pre_mlp.layers[1].kernel.numpy()
np.savez(out, **d)
