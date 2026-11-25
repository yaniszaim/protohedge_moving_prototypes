import sys, numpy as np
sys.path.insert(0, "/Users/yaniszaim/deephedging moveable prototypes/v15")
import v15
from pathlib import Path
v15.ROOT = Path(sys.argv[1])
v15.repro.setup(1)
world, _ = v15.repro.build_worlds("bs", "paper", 2000)
init = {}
for layer in ("plain", "mlp"):
    for moving in (False, True):
        for null in (False, True) if not moving else (False,):
            arm = v15.Arm("bs", "paper", layer, "kmeans", 10, moving, 1.0, null)
            v15.install_layer(layer, moving)
            gym = v15.build_gym(arm, v15.bank_path("bs", "paper", "kmeans", 10))
            gym(v15.repro.slice_tree(world.tf_data, 0, 64))
            L = gym.agent.proto_layer
            w = {"actions": L.prototype_actions_unbounded.numpy().copy()}
            if layer == "mlp":
                w["mlp0"] = L.pre_mlp.layers[0].kernel.numpy().copy()
            init[(layer, moving, null)] = w
            print(layer, "moving" if moving else "fixed", "null" if null else "", type(L).__name__, gym.num_trainable_weights)
for layer in ("plain", "mlp"):
    a, b, c = init[(layer, False, False)], init[(layer, True, False)], init[(layer, False, True)]
    print(layer, "fixed==moving:", {k: bool(np.array_equal(a[k], b[k])) for k in a}, " fixed==null:", {k: bool(np.array_equal(a[k], c[k])) for k in a})
