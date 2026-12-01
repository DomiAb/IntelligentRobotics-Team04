import argparse
import json
import os
import sys

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))) # DynaGuide-main, for core

from core.calvin_behaviors import validate_experiment_config
from core.goal_sequence import is_multigoal, validate_multigoal_config

"""
Makes the two vanilla-DynaGuide baselines of a chain task, to compare with our goal switching. Both are single-goal configs: no goal
switch, the same guidance the whole rollout, and the rollout only counts when every behavior of the chain happened (in any order,
"target_mode" : "all"). Same reset, robot poses and conditions as the chain, so with the same seed they start from the same scenes.
If the chain cuts off its first goal (max_steps of the first step), a baseline rollout ends after as many steps without any behavior
of the chain ("first_target_within"), so both are cut off alike.

    python dynaguide_scripts/make_chain_baselines.py --chain datasets/guidance_conditions/long_button_drawer_switch_5x5/experiment.json

Writes next to the chain's experiment.json:
    baseline_all_conditions.json   pos_examples = the conditions of every step at once. The paper's way to give several goals: the
                                   guidance weighs all conditions together (logsumexp), so it pulls to whichever goal is closest
    baseline_end_state.json        pos_examples = the conditions of the last step only. make_task renders each step in the scene the
                                   chain has reached by then, so these show the full end state (every earlier step done, the last one
                                   too): DynaGuide given only the final goal image
"""

DROP = ["goal_sequence", "switch", "description"] # multi-goal keys a single-goal config can't have


def chain_behaviors(config):
    """The behaviors of every step in order. Steps checked by "where" (blocks at a place) can't be scored without the sequence."""
    behaviors = list()
    for step in config["goal_sequence"]:
        if "where" in step or "any_behaviors" in step or len(step.get("behaviors", [])) == 0:
            raise ValueError(f"Step {step['name']}: only steps with plain behaviors can be scored without the goal sequence")
        behaviors += [name for name in step["behaviors"] if name not in behaviors]
    return behaviors


def make_baselines(chain_path):
    with open(chain_path, "r") as f:
        chain = json.load(f)
    if not is_multigoal(chain):
        raise ValueError(f"{chain_path} has no goal_sequence")
    validate_multigoal_config(chain)
    steps = chain["goal_sequence"]
    common = {key : value for key, value in chain.items() if key not in DROP}
    common["target_behaviors"] = chain_behaviors(chain)
    common["target_mode"] = "all"
    if steps[0].get("max_steps") is not None: # the chain's cut-off of its first goal: here, no behavior of the chain within that many steps
        common["first_target_within"] = steps[0]["max_steps"]
    names = " -> ".join(step["name"] for step in steps)
    variants = {
        "baseline_all_conditions" : {
            "description" : f"Vanilla DynaGuide baseline of the chain {names}: the conditions of every step at once, no goal switch. "
                            "Success when every behavior happened, in any order. Made with dynaguide_scripts/make_chain_baselines.py",
            "pos_examples" : [step["pos_examples"] for step in steps]},
        "baseline_end_state" : {
            "description" : f"Vanilla DynaGuide baseline of the chain {names}: only the conditions of the last step, which show the full "
                            "end state, no goal switch. Success when every behavior happened, in any order. Made with "
                            "dynaguide_scripts/make_chain_baselines.py",
            "pos_examples" : steps[-1]["pos_examples"]},
    }
    written = list()
    for name, variant in variants.items():
        config = {"description" : variant["description"], **common, "pos_examples" : variant["pos_examples"]}
        validate_experiment_config(config)
        path = os.path.join(os.path.dirname(chain_path), name + ".json")
        with open(path, "w") as f:
            json.dump(config, f, indent = 4)
        written.append(path)
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chain", type = str, nargs = "+", required = True, help = "experiment.json of chain tasks made by make_task.py")
    args = parser.parse_args()
    for chain_path in args.chain:
        try:
            for path in make_baselines(chain_path):
                print(f"wrote {path}")
        except (OSError, ValueError, KeyError) as error:
            sys.exit(f"{chain_path}: {error}")
