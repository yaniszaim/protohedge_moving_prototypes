"""Storage-only recovery for an existing V14 study; never retrains models.

Kept outside V14's scientific source fingerprint so an unchanged experiment can
resume after a full-disk interruption. Original code/config/hash guards remain
enabled. No cached result is deleted, converted, or silently accepted if corrupt.
"""

from contextlib import contextmanager
import errno
import hashlib
import json
from pathlib import Path
import shutil


GIB = 1024 ** 3


def _read(path):
    return json.loads(Path(path).read_text())


def _digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def inspect_saved_run(root, verify_hashes=True):
    """Read-only audit, including the committed batches of incomplete contexts."""
    root = Path(root).expanduser().resolve()
    protocol = _read(root / "protocol.json")
    if protocol.get("schema") != "moving_protohedge.v14.development.v1":
        raise ValueError("Not an existing V14 study root.")
    cfg = protocol["profile"]
    metadata = list(root.glob("stochastic_volatility/seed_*/**/metadata.json"))
    requests = list(root.glob("stochastic_volatility/seed_*/**/request.json"))
    if not metadata or {p.parent for p in metadata} != {p.parent for p in requests}:
        raise ValueError("Training is incomplete; this recovery path is for Parts D/E only.")
    choice = _read(root / "movement_choice.json")
    _read(root / "selector_pair.json")
    n, sizes = len(cfg["seeds"]), len(cfg["prototype_counts"])
    expected_fits = n * (1 + sizes + 8 + (sizes - 1) *
                        (4 if choice["moving"]["accept_updates"] else 3))
    if len(metadata) != expected_fits:
        raise ValueError(f"Expected {expected_fits} completed fits, found {len(metadata)}.")
    for path in metadata:
        state = path.parent / "gym_state.pt"
        if not state.is_file() or (verify_hashes and _digest(state) != _read(path)["state_sha256"]):
            raise ValueError(f"Model checkpoint missing or corrupted: {state}")

    complete, batches, partial, sizes_on_disk = 0, 0, [], []
    for seed in cfg["seeds"]:
        for split in ("train", "calibration", "test"):
            for index in range(cfg[f"selector_{split}_contexts"]):
                path = root / "selector" / f"seed_{seed}" / split / f"context_{index:04d}"
                saved = _read(path / "context.json") if (path / "context.json").exists() else None
                committed = {}
                for batch in range(cfg["selector_batches"]):
                    marker = path / f"batch_{batch}.json"
                    if not marker.exists():
                        continue
                    record = _read(marker)
                    outcome = marker.with_suffix(".pt")
                    if not outcome.is_file() or (verify_hashes and _digest(outcome) != record["sha256"]):
                        raise ValueError(f"Committed context batch missing or corrupted: {outcome}")
                    committed[outcome.name] = record["sha256"]
                    sizes_on_disk.append(outcome.stat().st_size)
                batches += len(committed)
                if saved is not None:
                    if len(committed) != cfg["selector_batches"] or saved["batch_sha256"] != committed:
                        raise ValueError(f"Completed context manifest is inconsistent: {path}")
                    complete += 1
                elif path.exists():
                    partial.append(dict(path=str(path.relative_to(root)), saved_batches=len(committed)))
    total = n * sum(cfg[f"selector_{s}_contexts"] for s in ("train", "calibration", "test"))
    remaining = total * cfg["selector_batches"] - batches
    # Float-array serialization and filesystem metadata need more than raw nbytes.
    per_batch = max([cfg["selector_batch_paths"] * 2 * 8 + 16384] + sizes_on_disk)
    estimated_bytes = int(remaining * per_batch * 1.25 + 256 * 1024 ** 2)
    return dict(root=str(root), completed_fits=len(metadata), expected_fits=expected_fits,
                completed_contexts=complete, expected_contexts=total,
                committed_batches=batches, remaining_batches=remaining,
                partial_contexts=partial, estimated_additional_bytes=estimated_bytes,
                estimated_additional_gib=estimated_bytes / GIB,
                free_gib=shutil.disk_usage(root).free / GIB,
                temporary_files=[str(p.relative_to(root)) for p in root.glob("**/*.tmp")],
                checksums_verified=verify_hashes)


def require_disk_space(root, additional_bytes=0, reserve_gib=2.0):
    if reserve_gib < 0 or additional_bytes < 0:
        raise ValueError("Disk-space budgets must be nonnegative.")
    free = shutil.disk_usage(root).free
    required = int(reserve_gib * GIB + additional_bytes)
    if free < required:
        raise OSError(errno.ENOSPC,
                      f"Insufficient free space: {free/GIB:.2f} GiB available; "
                      f"{required/GIB:.2f} GiB required including a {reserve_gib:.1f} GiB reserve. "
                      "Free space outside the study folder, then rerun this cell. "
                      "Completed models, contexts, and committed batches will be reused.", str(root))


def open_saved_study(root):
    """Attach to the exact saved protocol, without choosing a new output folder."""
    from deephedging import moving_prototypes_v14_utils as v14

    root = Path(root).expanduser().resolve()
    protocol = _read(root / "protocol.json")
    if protocol.get("schema") != "moving_protohedge.v14.development.v1":
        raise ValueError("Not an existing V14 study root.")
    if v14.code_hash() != protocol["code_sha256"]:
        raise RuntimeError("Scientific source files differ from this run. Do not change its "
                           "protocol or bypass the guard to resume; investigate the source changes.")
    # The original process lock and exact protocol guard both remain active.
    return v14.create_v14_study(protocol["profile"], output_root=root)


@contextmanager
def _disk_guard(study, reserve_gib):
    from deephedging import moving_prototypes_v14_selector as selector

    original = selector.atomic_torch

    def checked_write(value, path):
        payload_bytes = sum(getattr(array, "nbytes", 0) for array in value.values())
        require_disk_space(study["root"], max(1024 ** 2, 2 * payload_bytes), reserve_gib)
        return original(value, path)

    selector.atomic_torch = checked_write
    try:
        yield
    finally:
        selector.atomic_torch = original


def resume_selector_part(study, part, reserve_gib=2.0, verify_hashes=True):
    """Re-enter D or E; original batch markers skip all committed simulation work."""
    from deephedging import moving_prototypes_v14_selector as selector
    from deephedging import moving_prototypes_v14_utils as v14

    if part not in ("D", "E"):
        raise ValueError("Only Parts D and E are allowed; recovery never trains hedging models.")
    v14._guard_code(study)
    progress = inspect_saved_run(study["root"], verify_hashes=verify_hashes)
    require_disk_space(study["root"], progress["estimated_additional_bytes"], reserve_gib)
    print(f"Reusing {progress['completed_fits']} fits, {progress['completed_contexts']} contexts, "
          f"and {progress['committed_batches']} saved batches.", flush=True)
    for context in progress["partial_contexts"]:
        print(f"Resume {context['path']}: {context['saved_batches']} batches already saved.", flush=True)
    with _disk_guard(study, reserve_gib):
        return selector.run_part_d(study) if part == "D" else selector.run_part_e(study)
