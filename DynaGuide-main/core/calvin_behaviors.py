import h5py
import numpy as np
from collections import Counter

from core.calvin_utils import articulated_value, check_state_difference, validate_env_setup

"""
Goal conditions for CALVIN rollouts. The environment has no success signal of its own, so we detect what the robot achieved
from the states and compare this to the target_behaviors / avoid_behaviors of the experiment config. run_dynaguide.py only
asks this file whether the goal is decided, it doesn't look at the state itself.

A joint behavior counts when the joint starts on one side (ARTICULATED, the authors' segmentation thresholds of
data_processing_calvin/calvin_to_labeled_hdf5.py) and reaches the DONE value, about 87% of the way, on the other side.
The authors' end thresholds only show that the motion got going, e.g. a drawer that is half open. ARTICULATED stays as it is,
because the guidance conditions are cut and named with it (core/guidance_conditions.py, recombine_conditions.py).

The sanity_ behaviors replicate the original paper instead, to compare against the authors' numbers: the episode ends at the first
small change (check_state_difference) and is scored by what analyze_calvin_touch.py labels as the first interaction.
"""

BEHAVIORS = ["button_on", "button_off", "switch_on", "switch_off", "drawer_open", "drawer_close", "door_left", "door_right",
             "red_displace", "blue_displace", "pink_displace", "red_lift", "blue_lift", "pink_lift", "no_behavior"]

# state index, low, high, name when going from below low to above high, name when going from above high to below low
# the index is the one in the lowdim state, see generate_reset_state in calvin_utils.py
ARTICULATED = [(0, 0.05, 0.25, "door_left", "door_right"),
               (1, 0.05, 0.10, "drawer_open", "drawer_close"),
               (3, 0.01, 0.07, "switch_on", "switch_off"),
               (5, 0.2, 0.8, "button_on", "button_off")]

# where a behavior counts as finished, used by GoalTracker instead of the end threshold of ARTICULATED. Chosen from the resting
# positions in the debug set (in brackets), with a margin so a joint that stops a little short still counts:
# door right [0 to 0.025] and left [0.272 to 0.28], drawer closed [0] and open [0.178 to 0.217], switch off [0] and on [0.088]
# The button isn't here: green_light is 0 or 1, so ARTICULATED already means the light switched
COMPLETED = {"door_left" : 0.26, "door_right" : 0.035,
             "drawer_open" : 0.15, "drawer_close" : 0.015,
             "switch_on" : 0.08, "switch_off" : 0.008}

# where a behavior counts as done for the success of a rollout (GoalTracker, SequentialGoalTracker) and so for the oracle switch: about
# 87% of the way between the resting positions (door 0 to 0.28, drawer 0 to 0.2, switch 0 to 0.088), the switch 80% (since 2026-11-30,
# 87% before: the robot often leaves the slider at about 80%, where the light has long been on, it goes on at half the way). Looser than
# COMPLETED, because DynaGuide and the base policy often stop a little short of the end. COMPLETED stays for choosing the conditions and
# robot poses, which should show the finished state. drawer_open (75%) and door_right (87.5%) were already this loose and stay as they are
DONE = {"door_left" : 0.245, "door_right" : 0.035,
        "drawer_open" : 0.15, "drawer_close" : 0.025,
        "switch_on" : 0.0704, "switch_off" : 0.0176}

# a joint behavior also counts when the joint had already moved up to this part of the way when it was last on its start side, e.g. a
# switch pushed a little during the step before. The authors' ARTICULATED thresholds stay where they are looser (the drawer closing)
START_SHARE = 0.25
JOINT_RANGE = {0 : (0.0, 0.28), 1 : (0.0, 0.2), 3 : (0.0, 0.088)} # state index: resting ends of the door, drawer and switch


def start_sides(idx, low, high):
    """Below the first number the joint is on the start side of the rising behavior, above the second on that of the falling one."""
    if idx not in JOINT_RANGE:
        return low, high
    lo, hi = JOINT_RANGE[idx]
    return max(low, lo + START_SHARE * (hi - lo)), min(high, hi - START_SHARE * (hi - lo))


BLOCKS = {"red_displace" : 6, "blue_displace" : 12, "pink_displace" : 18} # index of the block position
LIFTS = {"red_lift" : 6, "blue_lift" : 12, "pink_lift" : 18}
ON_AVOID = ["end", "record"]
TARGET_MODES = ["any", "all"] # what a config's target_mode can be: one of the targets is enough (default), or every target, in any order # what a config's on_avoid can be: end the rollout when something to avoid happens, or only record it
BLOCK_MOVED = 0.01
BLOCK_LIFTED = 0.03 # higher than where the block was by this much, while the robot is at it. A block is 0.04 high
BLOCK_ROBOT_NEAR = 0.1 # so we don't count a block that moves with the drawer

SANITY_BEHAVIORS = ["sanity_" + name for name in BEHAVIORS]
SANITY_ANY = "sanity_any" # any interaction counts, for the control runs of the paper


def get_behavior_goals(config):
    """Reads the goals of an experiment config. Unknown names raise an error, because a typo would silently score 0."""
    targets = config.get("target_behaviors", [])
    avoid = config.get("avoid_behaviors", [])
    unknown = [name for name in targets + avoid if name not in BEHAVIORS + SANITY_BEHAVIORS + [SANITY_ANY]]
    if len(unknown) > 0:
        raise ValueError(f"Unknown behaviors {unknown} in the experiment config. Choose from {BEHAVIORS + SANITY_BEHAVIORS + [SANITY_ANY]}")
    if is_sanity(config) and any(not name.startswith("sanity_") for name in targets + avoid):
        raise ValueError("Don't mix sanity_ behaviors with normal ones, they end the rollout in different ways.")
    if SANITY_ANY in targets:
        targets = [name for name in SANITY_BEHAVIORS if name != "sanity_no_behavior"]
    return targets, avoid


def target_mode(config):
    """"all" when every target has to happen (in any order), like a chain scored without a goal_sequence. "any" by default."""
    mode = config.get("target_mode", "any")
    if mode not in TARGET_MODES:
        raise ValueError(f"target_mode: choose from {TARGET_MODES}, got {mode}")
    return mode


def is_sanity(config):
    return any(name.startswith("sanity_") for name in config.get("target_behaviors", []) + config.get("avoid_behaviors", []))


def validate_experiment_config(config):
    """
    Raises an error for a config whose goals can't be scored: a typo in env_setup or in the behaviors, or a goal that the
    GoalTracker can't detect from the start state, like drawer_open from a drawer that is already open or half open.
    """
    targets, avoid = get_behavior_goals(config)
    if target_mode(config) == "all" and is_sanity(config):
        raise ValueError("target_mode all needs normal behaviors, the sanity_ ones end at the first change")
    if config.get("on_avoid", "end") not in ON_AVOID:
        raise ValueError(f"on_avoid: choose from {ON_AVOID}, got {config['on_avoid']}")
    within = config.get("first_target_within")
    if within is not None and (not isinstance(within, int) or isinstance(within, bool) or within <= 0 or len(targets) == 0 or is_sanity(config)):
        raise ValueError(f"first_target_within: a positive number of env steps, for a config with normal targets. Got {within}")
    env_setup = config["env_setup"]
    validate_env_setup(env_setup)
    if is_sanity(config):
        return # the SanityTracker doesn't use these thresholds
    for joint, (idx, low, high, rising, falling) in zip(["sliding_door", "drawer", "switch", "green_light"], ARTICULATED):
        if joint not in env_setup:
            continue
        start = articulated_value(joint, env_setup[joint])
        if rising in targets + avoid and start >= low:
            raise ValueError(f"env_setup {joint} starts at {start}, but {rising} is only detected when starting below {low}")
        if falling in targets + avoid and start <= high:
            raise ValueError(f"env_setup {joint} starts at {start}, but {falling} is only detected when starting above {high}")


def label_first_interaction(states, proprio):
    """
    The labels of generate_detailed_behavior_distribtuion in analyze_calvin_touch.py: the first small motion of an episode.
    A list because the robot can displace several blocks at once, these all count in the paper.
    """
    states, proprio = np.asarray(states), np.asarray(proprio)
    for state, robot in zip(states, proprio):
        delta = state - states[0]
        displaced = ["sanity_" + name for name, idx in BLOCKS.items()
                     if np.linalg.norm(robot[0:3] - state[idx:idx + 3]) < 0.1 and np.linalg.norm(delta[idx:idx + 3]) > 0.001]
        if len(displaced) > 0:
            return displaced

        if abs(delta[0]) > 0.05:
            return ["sanity_door_left" if delta[0] > 0 else "sanity_door_right"]
        if abs(delta[1]) > 0.05:
            return ["sanity_drawer_open" if delta[1] > 0 else "sanity_drawer_close"]
        if abs(delta[3]) > 0.02:
            return ["sanity_switch_on" if delta[3] > 0 else "sanity_switch_off"]
        if abs(delta[5]) > 0.01:
            return ["sanity_button_on" if delta[5] > 0 else "sanity_button_off"]
    return ["sanity_no_behavior"]


def detect_behaviors(reference, state, proprio, lowest = None, highest = None):
    """
    The behaviors that state shows compared to reference: a joint that went from one side (ARTICULATED) to DONE on the other,
    a block that moved (displace) or rose (lift) while the robot is at it. The GoalTracker compares with the start of the episode,
    the SequentialGoalTracker of core/goal_sequence.py with the start of the current goal step.
    - lowest, highest: the lowest and highest joint values since the reference, if given. Then a joint counts if it was on the start side
      at any moment, not only at the reference, so a switch that was on at the start, went off and on again shows switch_on
    """
    lowest = reference if lowest is None else lowest
    highest = reference if highest is None else highest
    detected = list()
    for idx, low, high, rising, falling in ARTICULATED: # start within START_SHARE of the start end (or beyond the authors' threshold), end at DONE
        start_low, start_high = start_sides(idx, low, high)
        if lowest[idx] < start_low and state[idx] > DONE.get(rising, high):
            detected.append(rising)
        if highest[idx] > start_high and state[idx] < DONE.get(falling, low):
            detected.append(falling)
    for name, idx in BLOCKS.items():
        moved = np.linalg.norm(state[idx:idx + 3] - reference[idx:idx + 3])
        if moved > BLOCK_MOVED and np.linalg.norm(proprio[0:3] - state[idx:idx + 3]) < BLOCK_ROBOT_NEAR:
            detected.append(name)
    for name, idx in LIFTS.items():
        if state[idx + 2] - reference[idx + 2] > BLOCK_LIFTED and np.linalg.norm(proprio[0:3] - state[idx:idx + 3]) < BLOCK_ROBOT_NEAR:
            detected.append(name)
    return detected


class GoalTracker:
    """
    Follows one episode. Call update() every step with the state, it returns True once the outcome is decided:
    a target was reached (every target with "target_mode" : "all") or something to avoid happened. With "on_avoid" : "record" in the config, something to avoid doesn't end it, but the
    episode still counts as failed. Without goals in the config it never returns True.
    With "first_target_within" : n it also ends (failed) when no target happened within n env steps, like the max_steps of the first
    step of a goal_sequence; make_chain_baselines.py copies it from there, so a chain and its baselines are cut off alike.
    """
    def __init__(self, config):
        self.targets, self.avoid = get_behavior_goals(config)
        self.end_on_avoid = config.get("on_avoid", "end") == "end"
        self.mode = target_mode(config)
        self.first_target_within = config.get("first_target_within")
        self.start_state = None
        self.achieved = list()
        self.t = -1 # env steps since the start, the start state is t = 0

    def update(self, state, proprio):
        self.t += 1
        if self.start_state is None:
            self.start_state = state
        for name in self.detect(state, proprio):
            if name not in self.achieved:
                self.achieved.append(name)
        if self.end_on_avoid and any(name in self.avoid for name in self.achieved):
            return True
        if self.first_target_within is not None and self.t > self.first_target_within and not any(name in self.achieved for name in self.targets):
            return True
        reached = [name in self.achieved for name in self.targets]
        return len(self.targets) > 0 and (all(reached) if self.mode == "all" else any(reached))

    def detect(self, state, proprio):
        return detect_behaviors(self.start_state, state, proprio)

    @property
    def behaviors(self):
        return self.achieved if len(self.achieved) > 0 else ["no_behavior"]


class SanityTracker:
    """
    Ends the episode like the paper: at the first small change of anything, whatever the goal of the config is.
    - binaries: the articulated states at the start of the episode, returned by generate_reset_state
    """
    def __init__(self, binaries):
        self.binaries = binaries
        self.states, self.proprios = list(), list()

    def update(self, state, proprio):
        self.states.append(state)
        self.proprios.append(proprio)
        return check_state_difference(self.states[0], state, proprio[0:3], self.binaries, for_display = False)

    @property
    def behaviors(self):
        return label_first_interaction(self.states, self.proprios)


def make_tracker(config, binaries):
    """Returns what ends the rollout, which depends on the behaviors in the experiment config."""
    return SanityTracker(binaries) if is_sanity(config) else GoalTracker(config)


def is_success(behaviors, targets, avoid, mode = "any"):
    """
    Success means any target happened (every target with mode "all", if there are targets) and nothing to avoid happened.
    None if the config has no goals.
    """
    if len(targets) == 0 and len(avoid) == 0:
        return None
    reached = [name in behaviors for name in targets]
    hit_target = len(targets) == 0 or (all(reached) if mode == "all" else any(reached))
    return hit_target and not any(name in avoid for name in behaviors)


def summarize_behaviors(episode_behaviors, config):
    """Takes the GoalTracker behaviors of each episode and returns the statistics that end up in the results json."""
    targets, avoid = get_behavior_goals(config)
    mode = target_mode(config)
    successes = [is_success(behaviors, targets, avoid, mode) for behaviors in episode_behaviors]
    has_goal = len(targets) > 0 or len(avoid) > 0
    counts = dict(Counter(name for behaviors in episode_behaviors for name in behaviors))
    summary = {
        "Target_Behaviors" : targets,
        "Target_Mode" : mode,
        "Avoid_Behaviors" : avoid,
        "Success_Rate" : float(np.mean(successes)) if has_goal and len(successes) > 0 else None,
        "Num_Success" : int(np.sum(successes)) if has_goal else None,
        "Behavior_Counts" : counts,
        "Episode_Behaviors" : episode_behaviors,
    }
    if is_sanity(config): # the "Full distribution" that the paper plots
        summary["Full_Distribution"] = {name : count / sum(counts.values()) for name, count in counts.items()}
    return summary


def replay_episode(states, proprio, config):
    """
    Runs the GoalTracker over a recorded episode, stopping where a rollout would have stopped. states and proprio are the state
    before the first step followed by the state after every step, see evaluate_dataset.
    """
    states, proprio = np.asarray(states), np.asarray(proprio)
    if states.ndim == 3: # collapse this if there's framestacking for the policy
        states, proprio = states[:, -1], proprio[:, -1]
    if is_sanity(config):
        return label_first_interaction(states, proprio)
    tracker = GoalTracker(config)
    for state, robot in zip(states, proprio):
        if tracker.update(state, robot):
            break
    return tracker.behaviors


def episode_states(demo):
    """The start state and the state after every step, like run_dynaguide.py feeds them. Files without next_obs miss the last step."""
    states, proprio = demo["obs"]["states"][()], demo["obs"]["proprio"][()]
    if "next_obs" in demo:
        states = np.concatenate([states[:1], demo["next_obs"]["states"][()]])
        proprio = np.concatenate([proprio[:1], demo["next_obs"]["proprio"][()]])
    return states, proprio


def evaluate_dataset(hdf5_name, config):
    """Evaluates a rollout file that was saved with --dataset_path and --dataset_obs."""
    with h5py.File(hdf5_name, "r") as dataset:
        data_grp = dataset["data"]
        demos = sorted(data_grp.keys(), key = lambda x: int(x.split("_")[-1]))
        if len(demos) > 0 and "obs" not in data_grp[demos[0]]:
            raise KeyError(f"{hdf5_name} has no observations. Run the rollouts with --dataset_obs")
        episode_behaviors = [replay_episode(*episode_states(data_grp[demo]), config) for demo in demos]
    summary = summarize_behaviors(episode_behaviors, config)
    summary["Num_Episode"] = len(demos)
    return summary
