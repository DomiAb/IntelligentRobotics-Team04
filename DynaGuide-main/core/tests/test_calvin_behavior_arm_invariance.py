import numpy as np

from core.calvin_behaviors import GoalTracker, label_first_interaction
from core.calvin_utils import check_state_difference


def _state_with_red_block_x(x):
    state = np.zeros(24)
    state[6] = x
    return state


def test_goal_completion_for_block_displacement_does_not_depend_on_robot_position():
    initial = _state_with_red_block_x(0.0)
    displaced = _state_with_red_block_x(0.02)
    outcomes = []
    for robot_position in (np.array([0.0, 0.0, 0.0]), np.array([10.0, 10.0, 10.0])):
        tracker = GoalTracker({"target_behaviors": ["red_displace"]})
        tracker.update(initial, robot_position)
        outcomes.append(tracker.update(displaced, robot_position))

    assert outcomes == [True, True]


def test_sanity_completion_and_label_do_not_depend_on_robot_position():
    initial = _state_with_red_block_x(0.0)
    displaced = _state_with_red_block_x(0.002)
    binaries = [False] * 4
    outcomes = [
        check_state_difference(initial, displaced, robot_position, binaries)
        for robot_position in (np.zeros(3), np.full(3, 10.0))
    ]

    assert outcomes == [True, True]
    assert label_first_interaction([initial, displaced], [np.zeros(15), np.full(15, 10.0)]) == [
        "sanity_red_displace"
    ]
