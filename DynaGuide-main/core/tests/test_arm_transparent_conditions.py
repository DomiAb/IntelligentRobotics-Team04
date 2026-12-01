import h5py
import numpy as np

from core.embedder_datasets import prepare_arm_transparent_conditions


class FakeRobot:
    def reset(self, state):
        self.state = np.asarray(state)


class FakeScene:
    def reset(self, state, shuffle_movable_objects):
        self.state = np.asarray(state)
        assert shuffle_movable_objects is False


class FakeCalvinEnv:
    def __init__(self):
        self.robot = FakeRobot()
        self.scene = FakeScene()

    def get_arm_transparent_obs(self):
        value = float(self.scene.state[0] + self.robot.state[0]) / 255
        image = np.full((3, 2, 2), value, dtype=np.float32)
        return {"third_person": image, "eye_in_hand": image}


def _write_condition_file(path):
    with h5py.File(path, "w") as data_file:
        data = data_file.create_group("data")
        demo = data.create_group("demo_0")
        demo.create_dataset("actions", data=np.zeros((2, 7), dtype=np.float32))
        demo.create_dataset("obs/states", data=np.array([[1] * 24, [2] * 24], dtype=np.float32))
        demo.create_dataset("obs/proprio", data=np.array([[3] * 15, [4] * 15], dtype=np.float32))
        raw_images = np.full((2, 2, 2, 3), 9, dtype=np.uint8)
        demo.create_dataset("obs/third_person", data=raw_images)
        demo.create_dataset("obs/eye_in_hand", data=raw_images)


def test_legacy_conditions_are_rendered_to_temporary_arm_transparent_images(tmp_path):
    source_path = tmp_path / "legacy.hdf5"
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    _write_condition_file(source_path)

    (prepared_path,) = prepare_arm_transparent_conditions(
        [str(source_path)], FakeCalvinEnv(), str(cache_dir)
    )

    assert prepared_path != str(source_path)
    with h5py.File(source_path, "r") as source, h5py.File(prepared_path, "r") as prepared:
        assert "dynaguide_arm_transparent" not in source["data"].attrs
        assert np.all(source["data/demo_0/obs/third_person"][:] == 9)
        assert prepared["data"].attrs["dynaguide_arm_transparent"]
        demo_obs = prepared["data/demo_0/obs"]
        assert np.all(demo_obs["third_person_arm_visible"][:] == 9)
        expected = np.array([4, 6], dtype=np.uint8)[:, None, None, None]
        assert np.all(demo_obs["third_person"][:] == expected)
        assert np.all(demo_obs["eye_in_hand"][:] == expected)
