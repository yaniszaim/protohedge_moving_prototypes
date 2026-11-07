import errno
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from deephedging import moving_prototypes_v14_recovery as recovery


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def interrupted_cache(tmp_path):
    cfg = dict(seeds=[1], prototype_counts=[2], selector_train_contexts=2,
               selector_calibration_contexts=0, selector_test_contexts=0,
               selector_batches=5, selector_batch_paths=32)
    write_json(tmp_path / "protocol.json", dict(schema="moving_protohedge.v14.development.v1", profile=cfg))
    write_json(tmp_path / "movement_choice.json", dict(moving=dict(accept_updates=False)))
    write_json(tmp_path / "selector_pair.json", {})
    for i in range(10):
        path = tmp_path / "stochastic_volatility" / "seed_1" / f"model_{i}"
        write_json(path / "request.json", {})
        (path / "gym_state.pt").write_bytes(b"test-checkpoint")
        write_json(path / "metadata.json", dict(state_sha256=recovery._digest(path / "gym_state.pt")))
    for index, count in [(0, 5), (1, 3)]:
        path = tmp_path / "selector" / "seed_1" / "train" / f"context_{index:04d}"
        path.mkdir(parents=True)
        hashes = {}
        for batch in range(count):
            outcome = path / f"batch_{batch}.pt"
            outcome.write_bytes(b"test-outcome")
            hashes[outcome.name] = recovery._digest(outcome)
            write_json(outcome.with_suffix(".json"), dict(sha256=hashes[outcome.name]))
        if count == 5:
            write_json(path / "context.json", dict(batch_sha256=hashes))
    return tmp_path


def test_audit_retains_partial_batches_and_is_read_only(interrupted_cache):
    files = list(interrupted_cache.rglob("*"))
    before = {str(p): (recovery._digest(p), p.stat().st_mtime_ns) for p in files if p.is_file()}
    result = recovery.inspect_saved_run(interrupted_cache)
    assert result["completed_fits"] == 10
    assert result["completed_contexts"] == 1
    assert result["committed_batches"] == 8
    assert result["remaining_batches"] == 2
    assert result["partial_contexts"][0]["saved_batches"] == 3
    after = {str(p): (recovery._digest(p), p.stat().st_mtime_ns) for p in files if p.is_file()}
    assert before == after


@pytest.mark.parametrize("target", ["checkpoint", "batch", "manifest"])
def test_corruption_is_not_silently_discarded(interrupted_cache, target):
    if target == "checkpoint":
        path = next(interrupted_cache.glob("stochastic_volatility/**/gym_state.pt"))
        path.write_bytes(b"corrupted")
    elif target == "batch":
        path = next(interrupted_cache.glob("selector/**/batch_0.pt"))
        path.write_bytes(b"corrupted")
    else:
        path = next(interrupted_cache.glob("selector/**/context.json"))
        write_json(path, dict(batch_sha256={}))
    with pytest.raises(ValueError, match="corrupted|inconsistent"):
        recovery.inspect_saved_run(interrupted_cache)
    assert path.exists()


def test_disk_reserve_stops_before_writing(tmp_path, monkeypatch):
    monkeypatch.setattr(recovery.shutil, "disk_usage", lambda _: SimpleNamespace(free=2 * recovery.GIB))
    with pytest.raises(OSError) as error:
        recovery.require_disk_space(tmp_path, additional_bytes=1, reserve_gib=2)
    assert error.value.errno == errno.ENOSPC
    recovery.require_disk_space(tmp_path, additional_bytes=0, reserve_gib=2)


def test_recovery_notebook_is_clean_and_never_calls_training():
    import nbformat
    path = Path(__file__).resolve().parents[1] / "notebooks/moving-prototypes-v14-resume-selector.ipynb"
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    source = "\n".join(c.source for c in notebook.cells if c.cell_type == "code")
    assert "4544f72040e0" in source
    for name in ("run_part_a", "run_part_b", "run_part_c", "fit_branch", "create_v14_study"):
        assert name not in source
    for cell in notebook.cells:
        if cell.cell_type == "code":
            compile(cell.source, path.name, "exec")


def test_disk_interruption_resumes_only_missing_context_batches(tmp_path, monkeypatch):
    import torch
    from deephedging import moving_prototypes_v14_utils as v14
    from deephedging import moving_prototypes_v14_selector as selector

    study = v14.create_v14_study("smoke", tmp_path / "study")
    cfg = study["config"]
    pair = dict(k=cfg["development_k"], moving=dict(name="moving"), static=dict(name="static"))
    monkeypatch.setattr(selector, "read_choice", lambda *_: pair)
    agent = SimpleNamespace(prototypes=torch.zeros(6, 5), initial_prototypes=torch.zeros(6, 5))
    monkeypatch.setattr(selector, "load_fit", lambda _: {"gym": SimpleNamespace(agent=agent)})
    monkeypatch.setattr(selector, "SimpleWorld_Spot_ATM", lambda config: SimpleNamespace(
        torch_data={"sample": torch.zeros(config["samples"], 1)}))
    monkeypatch.setattr(selector, "inception_features", lambda *_: {name: 0. for name in selector.FEATURES})
    calls = []
    def fake_gains(gym, data, batch):
        calls.append(len(data["sample"]))
        return torch.linspace(-1, 1, len(data["sample"]))
    monkeypatch.setattr(selector, "gains", fake_gains)
    for seed in cfg["seeds"]:
        for model in ("moving", "static"):
            path = v14._seed_root(study, seed) / f"k{pair['k']}" / model
            path.mkdir(parents=True)
            (path / "gym_state.pt").write_bytes(b"mock-model-for-cache-resume-test")
    original = selector.atomic_torch
    writes = []
    def interrupt(value, path):
        if len(writes) == 3:
            raise OSError(errno.ENOSPC, "simulated full disk")
        original(value, path)
        writes.append(path)
    monkeypatch.setattr(selector, "atomic_torch", interrupt)
    with pytest.raises(OSError, match="simulated full disk"):
        selector.generate_contexts(study)
    before = {p: (recovery._digest(p), p.stat().st_mtime_ns) for p in writes}
    assert len(before) == 3
    calls_before = len(calls)
    monkeypatch.setattr(selector, "atomic_torch", original)
    with recovery._disk_guard(study, reserve_gib=0):
        table = selector.generate_contexts(study)
    contexts = len(cfg["seeds"]) * sum(cfg[f"selector_{s}_contexts"] for s in ("train", "calibration", "test"))
    assert len(table) == contexts
    assert len(calls) - calls_before == 2 * (contexts * cfg["selector_batches"] - 3)
    assert before == {p: (recovery._digest(p), p.stat().st_mtime_ns) for p in writes}
    assert selector.atomic_torch is original
    calls_before = len(calls)
    selector.generate_contexts(study)
    assert len(calls) == calls_before


def test_storage_wrapper_restores_original_writer_after_error(tmp_path, monkeypatch):
    from deephedging import moving_prototypes_v14_selector as selector
    original = selector.atomic_torch
    monkeypatch.setattr(recovery.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    with pytest.raises(OSError):
        with recovery._disk_guard(dict(root=tmp_path), reserve_gib=2):
            selector.atomic_torch({}, tmp_path / "batch.pt")
    assert selector.atomic_torch is original
    assert not (tmp_path / "batch.pt").exists()


def test_open_saved_study_preserves_fingerprint_and_source_guard(tmp_path, monkeypatch):
    from deephedging import moving_prototypes_v14_utils as v14
    original = v14.create_v14_study("smoke", tmp_path / "existing")
    resumed = recovery.open_saved_study(original["root"])
    assert resumed["root"] == original["root"]
    assert resumed["fingerprint"] == original["fingerprint"]
    assert resumed["protocol"] == original["protocol"]
    monkeypatch.setattr(v14, "code_hash", lambda: "changed")
    with pytest.raises(RuntimeError, match="Scientific source files differ"):
        recovery.open_saved_study(original["root"])
    with pytest.raises(FileNotFoundError):
        recovery.open_saved_study(tmp_path / "nonexistent")
    assert not (tmp_path / "nonexistent").exists()
