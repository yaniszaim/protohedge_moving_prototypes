"""Fast end-to-end smoke test for the corrected empirical pipeline."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from deephedging.panel_data_pipeline import EPISODE_SCHEMA, save_episode_dataset
from deephedging.prototype_extraction_torch import (
    build_prototype_payload,
    save_prototype_payload,
)
from deephedging.real_data_sweep_torch import (
    MODEL_FEATURES,
    objective_cfg,
    proto_model_cfg,
    training_cfg,
    vanilla_model_cfg,
    world_cfg,
)
from deephedging.run_train_torch import run_experiment


def _fixture_dataset(n_episodes=40, n_steps=5):
    rng = np.random.default_rng(17)
    returns = rng.normal(0.0, 0.01, size=(n_episodes, n_steps))
    spot = np.concatenate(
        [np.ones((n_episodes, 1)), np.cumprod(1.0 + returns, axis=1)], axis=1
    ).astype(np.float32)
    dates = np.arange(n_episodes)[:, None] * (n_steps + 2) + np.arange(n_steps + 1)
    dates = dates.astype(np.int64) + 18_000
    strike = np.ones(n_episodes, dtype=np.float32)
    intrinsic = np.maximum(spot[:, -1] - strike, 0.0).astype(np.float32)
    option_price = np.maximum(
        0.01,
        0.04 + 0.55 * (spot[:, :-1] - 1.0),
    ).astype(np.float32)
    return {
        "schema_version": np.asarray(EPISODE_SCHEMA),
        "ticker": np.asarray("SMOKE"),
        "n_steps": np.asarray(n_steps, dtype=np.int64),
        "strike_scale": np.asarray(1.0),
        "hedge_return_source": np.asarray("crsp_total_return"),
        "spot": spot,
        "spot_adjusted": spot.copy(),
        "hedge_gain": (spot[:, :-1] * returns).astype(np.float32),
        "option_price": option_price,
        "option_delta": np.full((n_episodes, n_steps), 0.55, dtype=np.float32),
        "option_vega": np.full((n_episodes, n_steps), 0.10, dtype=np.float32),
        "ivol": np.full((n_episodes, n_steps), 0.20, dtype=np.float32),
        "option_spread": np.full((n_episodes, n_steps), 0.002, dtype=np.float32),
        "dates": dates,
        "strike": strike,
        "premium": option_price[:, 0],
        "terminal_liability": intrinsic,
        "expiry_date": dates[:, -1],
        "contract_id": np.asarray([f"contract-{index}" for index in range(n_episodes)]),
        "adjustment_factor": np.ones(n_episodes, dtype=np.float32),
        "source_start_row": np.arange(n_episodes, dtype=np.int64) * (n_steps + 2),
        "source_end_row": np.arange(n_episodes, dtype=np.int64) * (n_steps + 2) + n_steps,
    }


def main():
    torch.set_num_threads(1)
    with TemporaryDirectory(prefix="protohedge_smoke_") as temporary:
        root = Path(temporary)
        data_path = save_episode_dataset(_fixture_dataset(), root / "episodes.npz")
        train, val = np.arange(28), np.arange(28, 34)
        world = world_cfg(data_path, train, val_indices=val, seed=11)
        train_settings = training_cfg(epochs=1, batch_size=14, epoch_refresh=1)
        train_settings["seed"] = 11
        vanilla = run_experiment(
            override_world=world,
            override_model=vanilla_model_cfg(),
            override_objective=objective_cfg("cvar"),
            override_training=train_settings,
        )
        payload = build_prototype_payload(
            vanilla["world"],
            n_prototypes=6,
            result=vanilla["training_result"],
            feature_names=MODEL_FEATURES,
            random_state=11,
        )
        prototype_path = save_prototype_payload(payload, root / "prototypes.pkl")
        moving_settings = training_cfg(
            epochs=2,
            batch_size=14,
            epoch_refresh=1,
            proto_anchor_weight=1e-4,
            prototype_lr_scale=0.5,
            prototype_unfreeze_epoch=0,
            selection_min_epoch=1,
        )
        moving_settings["seed"] = 11
        moving = run_experiment(
            override_world=world,
            override_model=proto_model_cfg(
                prototype_path,
                learn_prototypes=True,
                weighted_similarity=False,
            ),
            override_objective=objective_cfg("cvar"),
            override_training=moving_settings,
        )
        agent = moving["gym"].agent
        drift = torch.linalg.vector_norm(agent.prototypes - agent.initial_prototypes, dim=1)
        max_drift = float(drift.detach().max())
        if not torch.isfinite(drift).all() or max_drift <= 0.0:
            raise AssertionError("Moving prototypes did not update during the smoke run")
        gains = moving["training_result"]["gains"]
        if not torch.isfinite(gains).all():
            raise AssertionError("Smoke run produced non-finite gains")
        print(
            "corrected smoke passed:",
            f"episodes={len(train)}",
            f"steps={moving['world'].nSteps}",
            f"max_prototype_drift={max_drift:.6g}",
        )


if __name__ == "__main__":
    main()
