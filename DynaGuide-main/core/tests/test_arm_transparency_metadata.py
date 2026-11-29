import h5py
import pytest

from core.embedder_datasets import MultiviewDataset


def _write_minimal_dataset(path, arm_transparent):
    with h5py.File(path, "w") as data_file:
        data = data_file.create_group("data")
        if arm_transparent:
            data.attrs["dynaguide_arm_transparent"] = True
        demo = data.create_group("demo_0")
        demo.create_dataset("actions", shape=(2, 7), dtype="float32")


def test_dataset_rejects_arm_visible_images_when_transparency_is_required(tmp_path):
    path = tmp_path / "arm_visible.hdf5"
    _write_minimal_dataset(path, arm_transparent=False)

    with pytest.raises(ValueError, match="does not contain arm-transparent observations"):
        MultiviewDataset(path, action_chunk_length=1, cameras=["third_person"], require_arm_transparent=True)


def test_dataset_accepts_arm_transparent_images(tmp_path):
    path = tmp_path / "arm_transparent.hdf5"
    _write_minimal_dataset(path, arm_transparent=True)

    dataset = MultiviewDataset(path, action_chunk_length=1, cameras=["third_person"], require_arm_transparent=True)

    assert len(dataset) == 1
    dataset.h5_file.close()
