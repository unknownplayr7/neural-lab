"""Offline tests for checkpoint restoration used by the Streamlit upload flow."""

import io

import pytest
import torch

from neural_lab.checkpoints import can_save_resumable_checkpoint, restore_checkpoint
from neural_lab.model import CifarCNN, save_checkpoint
from neural_lab.experiments import (
    create_experiment_record,
    load_experiment_record,
    save_experiment_record,
    update_experiment_record,
)

COMPLETE_CONFIG = {
    "dataset_name": "cifar10",
    "batch_size": 16,
    "train_limit": 1000,
    "validation_limit": 1000,
    "test_limit": 1000,
    "augment": True,
    "seed": 7,
    "learning_rate": 0.001,
    "scheduler_enabled": False,
    "scheduler_patience": 2,
    "scheduler_factor": 0.5,
    "early_stopping_enabled": False,
    "early_stopping_patience": 5,
}


def _checkpoint_bytes(*, config=None, with_optimizer=True, with_scheduler=False, experiment_record_id=None):
    model = CifarCNN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3) if with_optimizer else None
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=2
        )
        if with_scheduler and optimizer is not None
        else None
    )
    buffer = io.BytesIO()
    save_checkpoint(
        buffer,
        model,
        epoch=4,
        optimizer=optimizer,
        scheduler=scheduler,
        history=[{"epoch": 1.0}, {"epoch": 2.0}, {"epoch": 3.0}, {"epoch": 4.0}],
        run_config=config,
        experiment_record_id=experiment_record_id,
        history_schema_version=None,
    )
    return buffer.getvalue()


def test_restore_resumable_checkpoint_restores_model_optimizer_and_progress():
    run_id = "6e2f4c8a-53f1-4d31-8f5b-1a7c9e3d5b20"
    restored = restore_checkpoint(
        _checkpoint_bytes(config=COMPLETE_CONFIG, experiment_record_id=run_id), device="cpu"
    )

    assert restored["resumable"] is True
    assert restored["current_epoch"] == 4
    assert len(restored["history"]) == 4
    assert restored["optimizer"] is not None
    assert restored["scheduler"] is None
    assert restored["run_config"] == COMPLETE_CONFIG
    assert restored["experiment_record_id"] == run_id
    assert can_save_resumable_checkpoint(
        restored["optimizer"], restored["run_config"], restored["class_names"]
    ) is True
    assert all(parameter.device.type == "cpu" for parameter in restored["model"].parameters())


def test_restore_scheduler_enabled_checkpoint_restores_scheduler_state():
    config = {**COMPLETE_CONFIG, "scheduler_enabled": True}
    restored = restore_checkpoint(
        _checkpoint_bytes(config=config, with_scheduler=True)
    )

    assert restored["resumable"] is True
    assert restored["scheduler"] is not None
    assert restored["scheduler"].state_dict()["factor"] == 0.5


def test_restore_incomplete_checkpoint_enters_inference_only_mode():
    restored = restore_checkpoint(
        _checkpoint_bytes(config={"dataset_name": "cifar10"}, with_optimizer=True)
    )

    assert restored["resumable"] is False
    assert restored["optimizer"] is None
    assert restored["scheduler"] is None
    assert restored["current_epoch"] == 0
    assert restored["history"] == []
    assert restored["run_config"] is None
    assert restored["class_names_verified"] is True
    assert can_save_resumable_checkpoint(
        restored["optimizer"], restored["run_config"], restored["class_names"]
    ) is False


def test_restore_rejects_invalid_metadata_before_returning_replacement_state():
    data = _checkpoint_bytes(config=COMPLETE_CONFIG)
    payload = torch.load(io.BytesIO(data), weights_only=True)
    payload["class_names"][0] = "unrelated_label"
    buffer = io.BytesIO()
    torch.save(payload, buffer)

    with pytest.raises(ValueError, match="canonical CIFAR class set"):
        restore_checkpoint(buffer.getvalue())


def test_restore_rejects_oversized_and_empty_uploads():
    with pytest.raises(ValueError, match="25 MiB"):
        restore_checkpoint(b"x" * (25 * 1024 * 1024 + 1))
    with pytest.raises(ValueError, match="empty"):
        restore_checkpoint(b"")


def test_restore_marks_legacy_custom_labels_as_unverified_inference_only():
    model = CifarCNN()
    buffer = io.BytesIO()
    save_checkpoint(
        buffer,
        model,
        epoch=2,
        class_names=tuple(f"custom_{index}" for index in range(10)),
    )
    restored = restore_checkpoint(buffer.getvalue())

    assert restored["class_names_verified"] is False
    assert restored["resumable"] is False
    assert restored["optimizer"] is None


def test_restore_legacy_checkpoint_without_experiment_id_remains_supported():
    restored = restore_checkpoint(_checkpoint_bytes(config=COMPLETE_CONFIG), device="cpu")
    assert restored["resumable"] is True
    assert restored["experiment_record_id"] is None


def test_restore_rejects_malformed_experiment_record_id():
    with pytest.raises(ValueError, match="experiment_record_id"):
        restore_checkpoint(
            _checkpoint_bytes(config=COMPLETE_CONFIG, experiment_record_id="../outside.json")
        )


def test_checkpoint_resume_continues_updating_original_experiment_record(tmp_path):
    record = create_experiment_record(
        COMPLETE_CONFIG, architecture="CifarCNN", device="cpu"
    )
    save_experiment_record(record, tmp_path)
    checkpoint = _checkpoint_bytes(
        config=COMPLETE_CONFIG, experiment_record_id=record["run_id"]
    )

    restored = restore_checkpoint(checkpoint, device="cpu")
    resumed_record = load_experiment_record(
        restored["experiment_record_id"], tmp_path
    )
    assert resumed_record is not None
    assert resumed_record["run_id"] == record["run_id"]

    continued_history = [
        *restored["history"],
        {
            "epoch": 5.0,
            "train_loss": 0.8,
            "train_accuracy": 0.75,
            "val_loss": 0.9,
            "val_accuracy": 0.72,
        },
    ]
    updated = update_experiment_record(resumed_record, continued_history)
    save_experiment_record(updated, tmp_path)

    reloaded = load_experiment_record(record["run_id"], tmp_path)
    assert reloaded is not None
    assert reloaded["run_id"] == record["run_id"]
    assert len(reloaded["history"]) == 5
    assert reloaded["history"][-1]["epoch"] == 5.0


def test_restore_preserves_rng_state_and_accepts_legacy_without_it():
    data = _checkpoint_bytes(config=COMPLETE_CONFIG)
    payload = torch.load(io.BytesIO(data), weights_only=True)
    assert isinstance(payload["rng_state"], dict)
    restored = restore_checkpoint(data, device="cpu")
    assert isinstance(restored["rng_state"], dict)

    payload.pop("rng_state")
    legacy = io.BytesIO()
    torch.save(payload, legacy)
    restored_legacy = restore_checkpoint(legacy.getvalue(), device="cpu")
    assert restored_legacy["resumable"] is True
    assert restored_legacy["rng_state"] is None


def test_checkpoint_resume_reproduces_next_epoch_with_saved_rng_state():
    from torch.utils.data import DataLoader, TensorDataset
    from neural_lab.rng import capture_rng_state, restore_rng_state
    from neural_lab.training import run_epoch, seed_everything

    seed_everything(31415)
    images = torch.randn(4, 3, 32, 32)
    labels = torch.tensor([0, 1, 2, 3])
    loader = DataLoader(TensorDataset(images, labels), batch_size=2, shuffle=False)
    model = CifarCNN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = torch.nn.CrossEntropyLoss()
    run_epoch(model, loader, criterion, torch.device("cpu"), optimizer=optimizer)
    history = [{
        "epoch": 1.0, "train_loss": 1.0, "train_accuracy": 0.5,
        "val_loss": 1.1, "val_accuracy": 0.4,
    }]
    rng_state = capture_rng_state()
    buffer = io.BytesIO()
    save_checkpoint(
        buffer, model, epoch=1, optimizer=optimizer, history=history,
        run_config=COMPLETE_CONFIG, rng_state=rng_state,
    )

    run_epoch(model, loader, criterion, torch.device("cpu"), optimizer=optimizer)
    uninterrupted = {key: value.detach().clone() for key, value in model.state_dict().items()}

    restored = restore_checkpoint(buffer.getvalue(), device="cpu")
    restore_rng_state(restored["rng_state"])
    run_epoch(
        restored["model"], loader, criterion, torch.device("cpu"),
        optimizer=restored["optimizer"],
    )
    for key, value in restored["model"].state_dict().items():
        assert torch.equal(value, uninterrupted[key])
