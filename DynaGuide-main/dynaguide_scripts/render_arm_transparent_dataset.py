import argparse
import json
import os
import sys

import h5py
import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)

from calvin_env.envs.play_table_env import PlayTableSimEnv


def make_env(env_config_path):
    with open(env_config_path, "r") as config_file:
        env_config = json.load(config_file)
    env_kwargs = dict(env_config["env_kwargs"])
    env_kwargs.update(show_gui=False, use_egl=False)
    return PlayTableSimEnv(**env_kwargs)


def render_dataset(input_path, output_path, env_config_path):
    if os.path.abspath(input_path) == os.path.abspath(output_path):
        raise ValueError("Input and output HDF5 paths must be different")
    if os.path.exists(output_path):
        raise FileExistsError(f"Refusing to overwrite {output_path}")

    env = make_env(env_config_path)
    try:
        with h5py.File(input_path, "r") as source, h5py.File(output_path, "w") as target:
            for name, value in source.attrs.items():
                target.attrs[name] = value
            for name in source:
                source.copy(name, target)

            data = target["data"]
            data.attrs["dynaguide_arm_transparent"] = True
            demos = sorted(data.keys(), key=lambda key: int(key.rsplit("_", 1)[-1]))
            for demo_name in demos:
                demo = data[demo_name]
                if "obs" not in demo:
                    continue
                obs = demo["obs"]
                missing = [key for key in ("states", "proprio", "third_person") if key not in obs]
                if missing:
                    raise KeyError(f"{demo_name} is missing observations needed for rendering: {missing}")

                states = obs["states"]
                proprio = obs["proprio"]
                frame_count = len(obs["third_person"])
                if len(states) != frame_count or len(proprio) != frame_count:
                    raise ValueError(
                        f"{demo_name} has {frame_count} images, {len(states)} states, and {len(proprio)} proprio frames"
                    )

                destinations = {}
                for camera_key in ("third_person", "eye_in_hand"):
                    if camera_key not in obs:
                        continue
                    visible = obs[camera_key]
                    shape, dtype = visible.shape, visible.dtype
                    compression = visible.compression
                    compression_opts = visible.compression_opts
                    obs.move(camera_key, f"{camera_key}_arm_visible")
                    visible = obs[f"{camera_key}_arm_visible"]
                    transparent = obs.create_dataset(
                        camera_key,
                        shape=shape,
                        dtype=dtype,
                        compression=compression,
                        compression_opts=compression_opts,
                    )
                    transparent.attrs["arm_transparent"] = True
                    destinations[camera_key] = (visible, transparent)

                for frame_index in range(frame_count):
                    env.robot.reset(proprio[frame_index])
                    env.scene.reset(states[frame_index], shuffle_movable_objects=False)
                    images = env.get_arm_transparent_obs()
                    for camera_key, (visible, transparent) in destinations.items():
                        image = np.transpose(images[camera_key], (1, 2, 0))
                        image = np.clip(image * 255, 0, 255).astype(visible.dtype)
                        if image.shape != transparent.shape[1:]:
                            raise ValueError(
                                f"{demo_name} {camera_key} frame has shape {image.shape}; "
                                f"expected {transparent.shape[1:]}"
                            )
                        transparent[frame_index] = image
                print(f"Rendered arm-transparent observations for {demo_name} ({frame_count} frames)")
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Create an HDF5 copy whose CALVIN camera observations are rendered with the robot visually transparent."
    )
    parser.add_argument("--input", required=True, help="Source HDF5 dataset or guidance-condition file")
    parser.add_argument("--output", required=True, help="New HDF5 file; existing files are not overwritten")
    parser.add_argument(
        "--env-config",
        default=os.path.join(_REPO, "configs", "calvin.json"),
        help="CALVIN simulator configuration used to replay the recorded states",
    )
    args = parser.parse_args()
    render_dataset(args.input, args.output, args.env_config)
