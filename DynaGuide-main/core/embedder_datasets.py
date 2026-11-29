
from torch.utils.data import Dataset
import hashlib
import h5py
import os
import shutil
import torch 
import numpy as np 


ARM_TRANSPARENT_CAMERAS = ("third_person", "eye_in_hand")


def prepare_arm_transparent_conditions(paths, calvin_env, cache_dir):
    """Return condition files with arm-transparent images, rendering legacy files on demand."""
    prepared = []
    for path in paths:
        with h5py.File(path, "r") as source:
            if bool(source["data"].attrs.get("dynaguide_arm_transparent", False)):
                prepared.append(path)
                continue

        digest = hashlib.sha256(os.path.abspath(path).encode("utf-8")).hexdigest()[:12]
        cached_path = os.path.join(cache_dir, f"{digest}_{os.path.basename(path)}")
        shutil.copy2(path, cached_path)
        _render_condition_file(cached_path, calvin_env)
        prepared.append(cached_path)
    return prepared


def _render_condition_file(path, calvin_env):
    with h5py.File(path, "r+") as condition_file:
        data = condition_file["data"]
        demos = sorted(data.keys(), key=lambda key: int(key.rsplit("_", 1)[-1]))
        for demo_name in demos:
            demo = data[demo_name]
            if "obs" not in demo:
                continue
            obs = demo["obs"]
            missing = [key for key in ("states", "proprio", "third_person") if key not in obs]
            if missing:
                raise KeyError(
                    f"{path} {demo_name} cannot be rendered arm-transparent; "
                    f"missing observations: {missing}"
                )

            states = obs["states"]
            proprio = obs["proprio"]
            frame_count = len(obs["third_person"])
            if len(states) != frame_count or len(proprio) != frame_count:
                raise ValueError(
                    f"{path} {demo_name} has {frame_count} images, "
                    f"{len(states)} states, and {len(proprio)} proprio frames"
                )

            destinations = {}
            for camera in ARM_TRANSPARENT_CAMERAS:
                if camera not in obs:
                    continue
                visible = obs[camera]
                if len(visible) != frame_count:
                    raise ValueError(
                        f"{path} {demo_name} has {len(visible)} {camera} images "
                        f"but {frame_count} state frames"
                    )
                shape, dtype = visible.shape, visible.dtype
                compression = visible.compression
                compression_opts = visible.compression_opts
                obs.move(camera, f"{camera}_arm_visible")
                visible = obs[f"{camera}_arm_visible"]
                transparent = obs.create_dataset(
                    camera,
                    shape=shape,
                    dtype=dtype,
                    compression=compression,
                    compression_opts=compression_opts,
                )
                transparent.attrs["arm_transparent"] = True
                destinations[camera] = (visible, transparent)

            for frame_index in range(frame_count):
                state = states[frame_index]
                robot_state = proprio[frame_index]
                if state.ndim == 2:
                    state = state[-1]
                if robot_state.ndim == 2:
                    robot_state = robot_state[-1]
                calvin_env.robot.reset(robot_state)
                calvin_env.scene.reset(state, shuffle_movable_objects=False)
                images = calvin_env.get_arm_transparent_obs()

                for camera, (visible, transparent) in destinations.items():
                    image = np.transpose(images[camera], (1, 2, 0))
                    image = np.clip(image * 255, 0, 255).astype(visible.dtype)
                    if image.shape != transparent.shape[1:]:
                        raise ValueError(
                            f"{path} {demo_name} {camera} frame has shape {image.shape}; "
                            f"expected {transparent.shape[1:]}"
                        )
                    transparent[frame_index] = image
            print(f"Rendered arm-transparent guidance images for {demo_name} ({frame_count} frames)")

        data.attrs["dynaguide_arm_transparent"] = True


"""
This the dataset used to train the dynamics model of DynaGuide 
"""
class MultiviewDataset(Dataset):
    def __init__(self, hdf5_file, action_chunk_length, cameras, padding = False, mode = "embedding", pad_mode = "zeros",
                 proprio = None, require_arm_transparent = False): # = ["agentview_image", "robot0_eye_in_hand_image"]):
        super().__init__()
        print(f"Using camera {cameras}")
        self.padding = padding # padding allows you to query to the end of a demosntration regardless of chunk length, typically true 

        self.length = 0
        self.proprio = proprio 
        self.h5_file = h5py.File(hdf5_file, "r")
        if require_arm_transparent and not self.h5_file["data"].attrs.get("dynaguide_arm_transparent", False):
            self.h5_file.close()
            raise ValueError(
                f"{hdf5_file} does not contain arm-transparent observations. "
                "Run dynaguide_scripts/render_arm_transparent_dataset.py first."
            )
        self.lengths_list = list()
        self.action_chunk_length = action_chunk_length
        self.pad_mode = pad_mode 

        self.cameras = cameras 
        self.demos_list = sorted(list(self.h5_file["data"].keys()), key = lambda x: int(x.split("_")[-1]))
        self.build_lengths_list()
        self.length = self.__len__()
        self.mode = mode # "embedding" means returning s, a, s_T. "classifier" means return s, a, Y

        self.sample_distribution = {} 
    
    def build_lengths_list(self):
        for demo in self.demos_list: 
            try:
                if not self.padding: 
                    self.lengths_list.append(self.h5_file["data"][demo]["actions"].shape[0] - (self.action_chunk_length))
                else:
                    self.lengths_list.append(self.h5_file["data"][demo]["actions"].shape[0])
            except:
                print(f"Skipped demo {demo} because it is empty!")

    def __len__(self):
        return sum(self.lengths_list)

    def close(self):
        self.h5_file.close()
    
    def parse_idx(self, idx): # index to demo number and index in the demo 
        demo = 0
        remaining_idx = idx 
        while remaining_idx >= self.lengths_list[demo]:
            remaining_idx -= self.lengths_list[demo]
            demo += 1
        return demo, remaining_idx
    
    def get_bounds_of_demo(self, demo):
        cum_demo = np.cumsum(self.lengths_list) 
        start = cum_demo[demo] - self.lengths_list[demo] 
        end = cum_demo[demo]
        return start, end 

    def smooth_one_hot(self, size, index, epsilon=0.1): # generates a (potentially) soft one-hot vector 
        vector = np.full(size, epsilon / (size - 1))  # Spread probability
        vector[index] = 1 - epsilon  # Assign main probability to the target
        return vector

    def __getitem__(self, idx):
        demo, remaining_idx = self.parse_idx(idx)
        selected_demo = self.h5_file["data"][self.demos_list[demo]]
        selected_state = {camera: np.transpose(selected_demo["obs"][camera][remaining_idx], (2, 0, 1)) for camera in self.cameras}
        last_selected_state = {camera: np.transpose(selected_demo["obs"][camera][-1], (2, 0, 1)) for camera in self.cameras}
        if self.proprio is not None: 
            selected_state[self.proprio] = selected_demo["obs"][self.proprio][remaining_idx]
            last_selected_state[self.proprio] = selected_demo["obs"][self.proprio][-1]

        if "label" in selected_demo:
            task_label = int(selected_demo["label"][remaining_idx]) 

        if self.mode == "classifier": 
            target = self.smooth_one_hot(4, task_label, 0) # not smooth anymore 
        else:
            target = last_selected_state 

        if not self.padding or remaining_idx + self.action_chunk_length <= self.lengths_list[demo]: # if we don't need padding 
            selected_actions = selected_demo["actions"][remaining_idx  : remaining_idx  + self.action_chunk_length]
            return selected_state, selected_actions, target
         
         # pad the actions based on the scheme 
        amount_to_pad = remaining_idx + self.action_chunk_length - self.lengths_list[demo]
        selected_actions = np.zeros((self.action_chunk_length, selected_demo["actions"].shape[1]))
        if self.pad_mode == "repeat":
            selected_actions[-amount_to_pad:] = selected_demo["actions"][-1]
        selected_actions[:-amount_to_pad] = selected_demo["actions"][remaining_idx : ]
        return selected_state, selected_actions, target

    def _get_cube_pos(self, idx): # only for the toy experiment! 
        demo, remaining_idx = self.parse_idx(idx)
        selected_demo = self.h5_file["data"][self.demos_list[demo]]
        return selected_demo["obs"]["states"][remaining_idx], selected_demo["obs"]["agent_pos"][remaining_idx]

    def get_labeled_item(self, idx): 
        """
        This function retrieves like __getitem__ except that it will also get the behavior label, useful for diagnostics and tests. It is not used during 
        normal DynaGuide operation. 
        """
        demo, remaining_idx = self.parse_idx(idx)
        selected_demo = self.h5_file["data"][self.demos_list[demo]]
        if "label" in selected_demo:
            label = int(selected_demo["label"][remaining_idx]) #1 if selected_demo["label"][remaining_idx] else 0
        elif "behavior" in selected_demo.attrs:
            label = selected_demo.attrs["behavior"]
        else:
            label = None

        selected_state = {camera: np.transpose(selected_demo["obs"][camera][remaining_idx], (2, 0, 1)) for camera in self.cameras}
        if self.proprio is not None: 
            selected_state[self.proprio] = selected_demo["obs"][self.proprio][remaining_idx]

        if not self.padding or remaining_idx + self.action_chunk_length <= self.lengths_list[demo]: 
            selected_actions = selected_demo["actions"][remaining_idx  : remaining_idx  + self.action_chunk_length]
            return selected_state, selected_actions, label

        amount_to_pad = remaining_idx + self.action_chunk_length - self.lengths_list[demo]
        selected_actions = np.zeros((self.action_chunk_length, selected_demo["actions"].shape[1]))
        if amount_to_pad == 0:
            selected_actions = selected_demo["actions"][remaining_idx : ]
        else:
            selected_actions[:-amount_to_pad] = selected_demo["actions"][remaining_idx : ]
        
        # this supports the padding mode for repeating 
        if self.pad_mode == "repeat":
            selected_actions[-amount_to_pad:] = selected_demo["actions"][-1]

        return selected_state, selected_actions, label

class ConditionSet:
    """
    Several guidance condition files used as one, for pos_examples / neg_examples with a list of files. Offers what
    calculate_classifier_guidance reads from a MultiviewDataset: lengths_list and get_labeled_item over all files in a row.
    """
    def __init__(self, files, **dataset_kwargs):
        self.files = files
        self.datasets = [MultiviewDataset(path, **dataset_kwargs) for path in files]
        self.lengths_list = [length for dataset in self.datasets for length in dataset.lengths_list]

    def __len__(self):
        return sum(self.lengths_list)

    def get_labeled_item(self, idx):
        for dataset in self.datasets:
            if idx < len(dataset):
                return dataset.get_labeled_item(idx)
            idx -= len(dataset)
        raise IndexError(idx)

    def close(self):
        for dataset in self.datasets:
            dataset.close()


def load_conditions(spec, **dataset_kwargs):
    """The conditions of pos_examples or neg_examples, see condition_files in core/calvin_utils.py for what spec can be."""
    from core.calvin_utils import condition_files
    files = condition_files(spec)
    print(f"Guidance conditions from {len(files)} file(s):" + "".join(f"\n    {path}" for path in files))
    return MultiviewDataset(files[0], **dataset_kwargs) if len(files) == 1 else ConditionSet(files, **dataset_kwargs)
