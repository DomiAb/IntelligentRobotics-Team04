import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) # DynaGuide-main, for core

from core.calvin_behaviors import GoalTracker, validate_experiment_config

CONFIG = {"env_setup" : {"drawer" : "closed", "switch" : "off"}, "target_behaviors" : ["drawer_open", "switch_on"], "target_mode" : "all",
          "first_target_within" : 5}


def run(tracker, states):
    for t, state in enumerate(states):
        if tracker.update(state, np.zeros(15)):
            return t
    return None


def test_no_target_in_time_ends_the_episode():
    still = [np.zeros(24)] * 20
    assert run(GoalTracker(CONFIG), still) == 6 # t > 5
    assert run(GoalTracker({**CONFIG, "first_target_within" : None}), still) is None


def test_a_target_in_time_keeps_it_going():
    states = [np.zeros(24)] * 3 + [np.array([0.0, 0.2] + [0.0] * 22)] * 17 # drawer open at t = 3, the switch never
    assert run(GoalTracker(CONFIG), states) is None


def test_validation():
    validate_experiment_config(CONFIG)
    for bad in [0, -1, 2.5, True]:
        with pytest.raises(ValueError):
            validate_experiment_config({**CONFIG, "first_target_within" : bad})
