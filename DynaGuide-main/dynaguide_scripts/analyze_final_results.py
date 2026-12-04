"""
Analysis of the final runs in results/final for the final presentation: reads every run (finished runs from their log, runs still going
from their console.txt), computes the tables and writes an Excel workbook with native charts, which can be restyled in Excel and copied
into PowerPoint.

    conda activate ml
    cd DynaGuide-main
    python dynaguide_scripts/analyze_final_results.py              # -> results/final_analysis/final_results.xlsx (tables + charts)
    python dynaguide_scripts/analyze_final_results.py --data-only  # -> results/final_analysis/final_results_data.xlsx (tables only)

Run it again whenever new results are copied into results/final. Finished runs are replayed from their rollout .hdf5 once (strict
in-order score of the ablations, when every goal was reached, the end state) and cached in results/final_analysis/cache, so a rerun
only replays new files. The look of the charts (colors, titles, labels, fonts, sizes) is set in STYLE below; everything can also be
changed in Excel afterwards. The data-only workbook has the same sheets and cells as the chart workbook: to update a workbook that was
restyled by hand, copy each sheet's table from the data-only workbook onto the same cells, and the charts follow.

Methods (same seeds, so the same start scenes, in all of them):
- base: the diffusion policy without guidance (scale 0), scored like the chain
- vanilla_end: DynaGuide as published, guided by the conditions of the last step only (the full end state), no goal switch
- vanilla_all: DynaGuide as published, guided by the conditions of every step at once, no goal switch
- guided: our multi-goal DynaGuide, the conditions of one step at a time, the visual goal switch moves on to the next step

Success rules:
- any order (the headline): every goal of the chain happened at some point of the episode, in any order. This is the ablations' own
  rule, the lenient one, so it can only favour the baselines.
- in order: the chain rule of core/goal_sequence.py (every step done in its turn, a joint may have moved at most 25% before its step).
  For the ablations it comes from replaying their states through the chain's SequentialGoalTracker.
- end state holds: the episode counts (any order) and every goal still holds in the last state, e.g. the drawer wasn't closed again.
"""
import argparse
import ast
import glob
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

import h5py
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)  # DynaGuide-main
sys.path.insert(0, REPO)

# --------------------------------------------------------------------------------------------------------------------------------
# What the runs are
# --------------------------------------------------------------------------------------------------------------------------------

RESULTS = os.path.join(REPO, "results", "final")
OUT = os.path.join(REPO, "results", "final_analysis")

# result folder -> method of its guided variant; the base_policy variant is always "base"
GROUPS = {"final_chains_1": "guided", "final_chains_2": "guided", "final_singles": "guided",
          "final_ablation_end_state": "vanilla_end", "final_ablation_all_conditions": "vanilla_all"}

# chains in the order of every chart, with their goals in chain order
CHAINS = {"button_drawer_switch": ["button_off", "drawer_open", "switch_on"],
          "switch_button_drawer": ["switch_on", "button_off", "drawer_open"],
          "door_drawer": ["door_right", "drawer_open"]}
SINGLES = {"drawer_open": ["drawer_open"]}  # single-goal runs of their own
METHODS = ["base", "vanilla_end", "vanilla_all", "guided"]  # order of the bars
GOAL_BUDGET = 450  # env steps per goal in the final runs, a single goal counts if done within this many steps

# where a goal still holds in the last state of an episode: at least half way, like the paper counts, and for the switch and the
# button their light (the switch's lightbulb goes on at about half the way), so a joint that only slid back a little isn't undone.
# State: 0 door (0.28 left, 0 right), 1 drawer (0 closed, 0.2 open), 3 switch, 4 lightbulb (switch), 5 green light (button)
HOLDS = {"door_right": lambda s: s[0] <= 0.14, "drawer_open": lambda s: s[1] >= 0.10,
         "switch_on": lambda s: s[4] > 0.5, "button_off": lambda s: s[5] < 0.5}
CACHE_VERSION = 4
# the paper's switch rule: the switch counts once its light turns on, at about half the slider's way (0.044 to 0.053 in our runs),
# instead of our 80% (core/calvin_behaviors.py DONE["switch_on"] = 0.0704). Our visual goal switch moves on when the light turns on.
PAPER_SWITCH_DONE = 0.044
UNDO = {"door_right": "door_left", "drawer_open": "drawer_close", "switch_on": "switch_off", "button_off": "button_on"}

# --------------------------------------------------------------------------------------------------------------------------------
# Look of the charts: change anything here, or restyle in Excel afterwards
# --------------------------------------------------------------------------------------------------------------------------------

STYLE = {
    "font": "Calibri",  # the font of 03_Final.pptx
    "title_size": 16, "axis_title_size": 12, "label_size": 12, "value_label_size": 11, "legend_size": 12,
    "text_color": "#262626", "muted_text_color": "#595959", "grid_color": "#e3e3e3", "axis_color": "#a6a6a6",
    "chart_width": 960, "chart_height": 500,  # pixels; 960 x 500 fills a 16:9 slide below its title
    "legend_position": "top",  # top, bottom, right, left, none
    "value_labels": True,  # numbers on the bars
    "error_bars": False,  # 95% Wilson intervals on the headline bars (the numbers are in the table either way)
    "gap": 70,  # space between groups of bars, % of a bar's width
    "methods": {  # label and color of each method, used in every chart
        "base": {"label": "Base policy (no guidance)", "color": "#9a9a9a"},
        "vanilla_end": {"label": "DynaGuide: end-state goal", "color": "#f47230"},
        "vanilla_all": {"label": "DynaGuide: all goals at once", "color": "#00b894"},
        "guided": {"label": "Sequential DynaGuide (ours)", "color": "#257de0"},
    },
    "methods_short": {"base": "Base policy", "vanilla_end": "End-state goal", "vanilla_all": "All goals at once",
                      "guided": "Ours"},  # where twelve bars share one axis (seeds, end state)
    "chains": {"button_drawer_switch": "Button → Drawer → Switch", "switch_button_drawer": "Switch → Button → Drawer",
               "door_drawer": "Door → Drawer"},
    "goals": {"button_off": "Button off", "drawer_open": "Drawer open", "switch_on": "Switch on", "door_right": "Door right"},
    "outcomes": {  # failure analysis of our chains
        "success": {"label": "Success", "color": "#257de0"},
        "cutoff": {"label": "First goal not reached in 800 steps", "color": "#ec4647"},
        "out_of_time": {"label": "Out of time in a later step", "color": "#f2a600"},
        "switch_error": {"label": "Goal switch too early / missed", "color": "#6a4ce2"},
        "done_early": {"label": "Goal done before its turn", "color": "#ee7fac"},
    },
    "switch_outcomes": {
        "correct": {"label": "Switched after the goal was done", "color": "#257de0"},
        "early": {"label": "Too early (goal not done)", "color": "#ec4647"},
        "missed": {"label": "Missed (goal done, no switch)", "color": "#f2a600"},
    },
    "seed_marker_color": "#262626",
    "seed_min_episodes": 20,  # a seed with fewer episodes so far (run still going) gets no dot and no lowest/highest seed
    "titles": {
        "headline": "Chain success: every goal in its turn, all still done at the end",
        "headline_paper": "Chain success with the paper's switch rule (light on = switch done)",
        "headline_any": "All goals reached at some point, any order (lenient)",
        "goals": "{chain}: baselines reach single goals, but rarely all of them",
        "single_vs_chain": "Each goal alone vs. inside a chain (done within 450 steps)",
        "failures": "Where our chains fail",
        "over_time": "{chain}: success over the episode",
        "switch": "Goal switch: when DynaGuide moved on to the next goal",
        "seeds": "Success per seed (5 × 100 rollouts, bar = pooled rate)",
        "side_effects": "Blocks pushed by accident, per 1000 env steps",
        "end_state": "Do the goals still hold at the end of the episode?",
    },
    "goal_label_with_condition_count": True,
    "all_goals_label": "All goals in one episode (= chain success)",  # last group of bars in the per-goal charts
    "single_vs_chain": {  # the three kinds of bars in "3 Single vs chain"
        "base": {"label": "Base policy, goal alone", "color": "#9a9a9a"},
        "alone": {"label": "Guidance, goal alone", "color": "#6aabf1"},
        "chain": {"label": "Guidance, goal inside a chain", "color": "#1757ac"},
    },  # "Drawer open (shown done in 2/3 goal sets)" in the per-goal charts
}

# --------------------------------------------------------------------------------------------------------------------------------
# Reading the runs
# --------------------------------------------------------------------------------------------------------------------------------

ROLLOUT_LINE = re.compile(r"Rollout (\d+) behavior: (\[[^\]]*\])(.*)$")


def goals_of(task):
    return CHAINS.get(task) or SINGLES[task]


def parse_console(path):
    """The per-rollout lines of a run that is still going (run_dynaguide.py prints one after every rollout)."""
    text = open(path, errors = "ignore").read().replace("\r", "\n")
    episodes = dict()
    for line in text.split("\n"):
        match = ROLLOUT_LINE.search(line)
        if match is None:
            continue
        episode = {"behaviors" : ast.literal_eval(match.group(2))}
        rest = match.group(3)
        steps = re.search(r"goal steps (\d+) / (\d+)", rest)
        if steps is not None:  # a goal sequence: chain or single goal of our method, or the base policy
            episode["steps_completed"] = int(steps.group(1))
            episode["success_in_order"] = " SUCCESS" in rest
            failure = re.search(r", failed: (.*?), DynaGuide moved on at", rest)
            episode["failure"] = failure.group(1) if failure else None
            switches = re.search(r"DynaGuide moved on at (\[.*\])", rest)
            episode["switches"] = ast.literal_eval(switches.group(1)) if switches else []
        episodes[int(match.group(1))] = episode
    return [episodes[i] for i in sorted(episodes)]


def chain_config(task):
    """The chain's own config (goal sequence), from any run folder of our method, to score the ablations in order."""
    for path in sorted(glob.glob(os.path.join(RESULTS, "final_*", f"{task}_seed*", "guided", "config.json"))):
        config = json.load(open(path))
        if "goal_sequence" in config:
            return config
    raise FileNotFoundError(f"No config.json with a goal_sequence for {task} in {RESULTS}")


def replay_file(hdf5_path, task, cache_dir):
    """
    Per episode of a rollout file: its length, when every goal had happened (any order, None if never), the in-order chain score and
    which goals hold in the last state. Cached by file name, size and time, the replay of a file takes about a second.
    """
    stat = os.stat(hdf5_path)
    key = re.sub(r"[^A-Za-z0-9_.-]", "_", os.path.relpath(hdf5_path, RESULTS))
    cache_path = os.path.join(cache_dir, key + ".json")
    if os.path.exists(cache_path):
        cached = json.load(open(cache_path))
        if cached.get("version") == CACHE_VERSION and cached["size"] == stat.st_size and cached["mtime"] == int(stat.st_mtime):
            return cached["episodes"]
    import core.calvin_behaviors as behaviors_module
    from core.calvin_behaviors import GoalTracker, episode_states
    from core.goal_sequence import replay_sequence  # slow import (torch), only needed for new files
    ours_rule = behaviors_module.DONE["switch_on"]
    goals = goals_of(task)
    config = chain_config(task) if task in CHAINS else None
    episodes = list()
    with h5py.File(hdf5_path, "r") as dataset:
        demos = sorted(dataset["data"].keys(), key = lambda name: int(name.split("_")[-1]))
        for demo in demos:
            states, proprio = episode_states(dataset["data"][demo])
            tracker, any_time = GoalTracker({"target_behaviors" : goals, "target_mode" : "all"}), None
            everything = GoalTracker({})  # every behavior from the start state, one rule for every method (side effects)
            for state, robot in zip(states, proprio):
                everything.update(state, robot)
                if any_time is None and tracker.update(state, robot):
                    any_time = tracker.t
            episode = {"length" : int(dataset["data"][demo].attrs["num_samples"]), "any_time" : any_time,
                       "behaviors_from_start" : list(everything.achieved),
                       "final_state" : [float(v) for v in states[-1][:6]]}
            if config is not None:
                strict = replay_sequence(states, proprio, config)
                episode["in_order"] = {"success" : strict["success"], "steps_completed" : strict["steps_completed"],
                                       "done_at" : [step["completed_at"] for step in strict["steps"]]}
            # the same with the paper's switch rule (a lower bound: an episode that ended under our rule can't go on in a replay)
            behaviors_module.DONE["switch_on"] = PAPER_SWITCH_DONE
            try:
                tracker, episode["any_time_paper"] = GoalTracker({"target_behaviors" : goals, "target_mode" : "all"}), None
                for state, robot in zip(states, proprio):
                    if tracker.update(state, robot):
                        episode["any_time_paper"] = tracker.t
                        break
                if config is not None:
                    episode["in_order_paper"] = replay_sequence(states, proprio, config)["success"]
            finally:
                behaviors_module.DONE["switch_on"] = ours_rule
            episodes.append(episode)
    os.makedirs(cache_dir, exist_ok = True)
    json.dump({"version" : CACHE_VERSION, "size" : stat.st_size, "mtime" : int(stat.st_mtime), "episodes" : episodes},
              open(cache_path, "w"))
    return episodes


def collect(cache_dir):
    """One row per episode of every run in results/final, and one row per planned run with its status."""
    rows, runs = list(), list()
    for group, guided_method in GROUPS.items():
        group_dir = os.path.join(RESULTS, group)
        if not os.path.isdir(group_dir):
            continue
        plan = json.load(open(os.path.join(group_dir, "plan.json")))
        for experiment, setup in plan["experiments"].items():
            task, seed_idx = experiment.rsplit("_seed", 1)
            variants = ["guided"] + (["base_policy"] if setup.get("base_policy", plan.get("base_policy", False)) else [])
            for variant in variants:
                method = "base" if variant == "base_policy" else guided_method
                run_dir = os.path.join(group_dir, experiment, variant)
                logs = glob.glob(os.path.join(run_dir, "*_log.json"))
                finished = os.path.exists(os.path.join(run_dir, "DONE")) and len(logs) > 0
                run = {"group" : group, "experiment" : experiment, "task" : task, "method" : method, "seed_idx" : int(seed_idx),
                       "seed" : setup.get("seed"), "planned" : plan["n_rollouts"],
                       "status" : "done" if finished else ("running" if os.path.exists(os.path.join(run_dir, "console.txt")) else "open"),
                       "episodes" : 0}
                base = {"group" : group, "task" : task, "method" : method, "seed_idx" : int(seed_idx), "seed" : setup.get("seed")}
                if finished:
                    log = json.load(open(logs[0]))
                    hdf5 = os.path.join(run_dir, json.load(open(os.path.join(run_dir, "DONE")))["rollout_file"])
                    replay = replay_file(hdf5, task, cache_dir) if os.path.exists(hdf5) else None
                    if "Episode_Goal_Steps" in log:  # goal sequence: our method, base policy
                        for i, episode in enumerate(log["Episode_Goal_Steps"]):
                            switches = log["Episode_Switches"][i]["switches"] if "Episode_Switches" in log else []
                            rows.append({**base, "ep" : i, "source" : "log", "behaviors" : episode["behaviors"],
                                         "success_in_order" : episode["success"], "steps_completed" : episode["steps_completed"],
                                         "failure" : episode["failure"], "done_at" : [s["completed_at"] for s in episode["steps"]],
                                         "events" : [s["events"] for s in episode["steps"]],
                                         "switches" : [(s["from_step"], s["t"]) for s in switches],
                                         **replay_columns(replay, i)})
                            if replay is None:
                                rows[-1]["success_in_order_paper"] = None
                            else:
                                rows[-1]["success_in_order_paper"] = replay[i].get("in_order_paper", episode["success"])
                    else:  # vanilla DynaGuide, scored by the GoalTracker
                        for i, behaviors in enumerate(log["Episode_Behaviors"]):
                            extra = replay_columns(replay, i)
                            strict = replay[i].get("in_order") if replay is not None else None
                            rows.append({**base, "ep" : i, "source" : "log", "behaviors" : behaviors,
                                         "success_in_order" : strict["success"] if strict else None,
                                         "steps_completed" : strict["steps_completed"] if strict else None,
                                         "failure" : None, "done_at" : strict["done_at"] if strict else None, "events" : None,
                                         "switches" : None, **extra,
                                         "success_in_order_paper" : replay[i].get("in_order_paper") if replay is not None else None})
                    run["episodes"] = len(log.get("Episode_Behaviors", []))
                elif run["status"] == "running":
                    episodes = parse_console(os.path.join(run_dir, "console.txt"))
                    for i, episode in enumerate(episodes):
                        rows.append({**base, "ep" : i, "source" : "console", "behaviors" : episode["behaviors"],
                                     "success_in_order" : episode.get("success_in_order"),
                                     "steps_completed" : episode.get("steps_completed"), "failure" : episode.get("failure"),
                                     "done_at" : None, "events" : None,
                                     "switches" : [(None, t) for _, t in episode.get("switches", [])] if "switches" in episode else None,
                                     "length" : None, "any_time" : None, "final" : None, "behaviors_from_start" : None,
                                     "any_time_paper" : None, "success_in_order_paper" : None})
                    run["episodes"] = len(episodes)
                runs.append(run)
    episodes = pd.DataFrame(rows)
    episodes["goals"] = episodes.task.map(goals_of)
    # any order: from the replay where there is one (one rule for every method), else from the behaviors of the log/console
    from_behaviors = [all(goal in behaviors for goal in goals) for goals, behaviors in zip(episodes.goals, episodes.behaviors)]
    episodes["success_any"] = [(not pd.isna(t)) if has else fb for t, has, fb in
                               zip(episodes.any_time, episodes.length.notna(), from_behaviors)]
    episodes["final"] = [None if state is None else {goal : bool(HOLDS[goal](state)) for goal in goals}
                         for state, goals in zip(episodes.final, episodes.goals)]
    episodes["end_holds"] = [None if final is None else bool(success and all(final.values()))
                             for final, success in zip(episodes.final, episodes.success_any)]
    # the real goal of a chain: every goal done in its turn, and all of them still done at the end
    episodes["success_full"] = [None if final is None or success is None or pd.isna(success) else bool(success and all(final.values()))
                                for final, success in zip(episodes.final, episodes.success_in_order)]
    episodes["success_any_paper"] = [None if not has else (not pd.isna(t))
                                     for t, has in zip(episodes.any_time_paper, episodes.length.notna())]
    episodes["success_full_paper"] = [None if final is None or success is None or pd.isna(success) else bool(success and all(final.values()))
                                      for final, success in zip(episodes.final, episodes.success_in_order_paper)]
    return episodes, pd.DataFrame(runs)


def replay_columns(replay, i):
    if replay is None:
        return {"length" : None, "any_time" : None, "final" : None, "behaviors_from_start" : None, "any_time_paper" : None}
    return {"length" : replay[i]["length"], "any_time" : replay[i]["any_time"], "final" : replay[i]["final_state"],
            "behaviors_from_start" : replay[i]["behaviors_from_start"], "any_time_paper" : replay[i]["any_time_paper"]}

# --------------------------------------------------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------------------------------------------------


def wilson(k, n, z = 1.96):
    """95% Wilson interval of a proportion, (nan, nan) without data."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, center - half), min(1.0, center + half)


def rate(values):
    """k, n, rate of a boolean column, ignoring missing values."""
    values = [bool(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return sum(values), len(values), (sum(values) / len(values) if len(values) > 0 else None)


def cell(value):
    """None instead of nan, so Excel gets an empty cell and the charts leave a gap."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return value

# --------------------------------------------------------------------------------------------------------------------------------
# Tables, one per sheet
# --------------------------------------------------------------------------------------------------------------------------------


def label(kind, key):
    return STYLE[kind][key]["label"] if isinstance(STYLE[kind][key], dict) else STYLE[kind][key]


# the success rules of the headline, column name -> episode column; the first one is the main chart
METRICS = {"In order, all still done at the end" : "success_full",
           "In order, all still done at the end (paper switch rule)" : "success_full_paper",
           "Any order" : "success_any",
           "Any order (paper switch rule)" : "success_any_paper",
           "In order" : "success_in_order",
           "In order (paper switch rule)" : "success_in_order_paper",
           "Any order, all still done at the end" : "end_holds"}


def headline_table(episodes):
    rows = list()
    for task in CHAINS:
        ours = episodes[(episodes.task == task) & (episodes.method == "guided")]
        for method in METHODS:
            data = episodes[(episodes.task == task) & (episodes.method == method)]
            row = {"Chain" : STYLE["chains"][task], "Method" : label("methods", method), "chain" : task, "method" : method,
                   "Seeds with data" : data.seed_idx.nunique()}
            for name, column in METRICS.items():
                k, n, p = rate(data[column])
                lo, hi = wilson(k, n)
                row[name] = p
                row[f"{name}: episodes"] = n
                row[f"{name}: CI minus"] = None if p is None else p - lo
                row[f"{name}: CI plus"] = None if p is None else hi - p
                k_ours, n_ours, _ = rate(ours[column])
                row[f"{name}: Fisher p vs ours"] = (fisher_exact([[k_ours, n_ours - k_ours], [k, n - k]])[1]
                                                    if method != "guided" and n > 0 and n_ours > 0 else None)
            main = list(METRICS.values())[0]
            per_seed = data.dropna(subset = [main]).groupby("seed_idx")[main].agg(lambda v: np.mean([bool(x) for x in v]))
            sizes = data.dropna(subset = [main]).groupby("seed_idx").size()
            per_seed = per_seed[sizes >= STYLE["seed_min_episodes"]]
            row["Lowest seed (main rule)"] = per_seed.min() if len(per_seed) else None
            row["Highest seed (main rule)"] = per_seed.max() if len(per_seed) else None
            rows.append(row)
    return pd.DataFrame(rows)


def goals_table(episodes):
    rows = list()
    for task, goals in CHAINS.items():
        for number, goal in enumerate(goals):
            shown = len(goals) - number  # the conditions of step j show the goals of steps <= j done
            row = {"Chain" : STYLE["chains"][task], "Goal" : STYLE["goals"][goal], "chain" : task, "goal" : goal,
                   "Shown done in goal sets (all at once)" : f"{shown}/{len(goals)}"}
            for method in METHODS:
                data = episodes[(episodes.task == task) & (episodes.method == method)]
                row[label("methods", method)] = np.mean([goal in b for b in data.behaviors]) if len(data) else None
                row[f"n {method}"] = len(data)
            rows.append(row)
        row = {"Chain" : STYLE["chains"][task], "Goal" : STYLE["all_goals_label"], "chain" : task, "goal" : "all",
               "Shown done in goal sets (all at once)" : ""}
        for method in METHODS:  # what the chain needs: every goal in the same episode (any order, the headline)
            data = episodes[(episodes.task == task) & (episodes.method == method)]
            row[label("methods", method)] = data.success_any.mean() if len(data) else None
            row[f"n {method}"] = len(data)
        rows.append(row)
    return pd.DataFrame(rows)


def step_durations(done_at):
    """Steps each step of an episode took, None after the last finished one."""
    out, previous = list(), 0
    for t in done_at or []:
        if t is None:
            break
        out.append(t - previous)
        previous = t
    return out


def single_vs_chain_table(episodes):
    """Each goal alone (first goal of a chain, or its own run) and after the goals before it, both within GOAL_BUDGET steps."""
    contexts = [("button_off", "alone", "button_drawer_switch", 0), ("button_off", "after switch", "switch_button_drawer", 1),
                ("switch_on", "alone", "switch_button_drawer", 0), ("switch_on", "after button, drawer", "button_drawer_switch", 2),
                ("drawer_open", "alone", "drawer_open", 0), ("drawer_open", "after button", "button_drawer_switch", 1),
                ("drawer_open", "after switch, button", "switch_button_drawer", 2), ("drawer_open", "after door", "door_drawer", 1),
                ("door_right", "alone", "door_drawer", 0)]
    rows = list()
    for goal, context, task, step in contexts:
        row = {"Goal" : STYLE["goals"][goal], "Context" : context, "Run" : STYLE["chains"].get(task, "own run"), "goal" : goal}
        for method in ["base", "guided"]:
            data = episodes[(episodes.task == task) & (episodes.method == method) & (episodes.source == "log")]
            durations = [step_durations(d) for d in data.done_at]
            started = [d for d in durations if len(d) >= step]  # the step started: every step before it was done
            done = [len(d) > step and d[step] <= GOAL_BUDGET for d in started]
            k, n = sum(done), len(done)
            lo, hi = wilson(k, n)
            name = "Base policy" if method == "base" else "Ours"
            row[f"{name}: started"] = n
            row[f"{name}: done within {GOAL_BUDGET}"] = k
            row[f"{name}: rate"] = k / n if n else None
            row[f"{name}: CI low"], row[f"{name}: CI high"] = lo, hi
        if context != "alone":
            row["Base policy: rate"] = None  # few base rollouts get this far, see the counts
        rows.append(row)
    return pd.DataFrame(rows)


def classify_failure(row, goals):
    """Why an episode of our method failed. Needs the log (switch times, step times)."""
    if row.success_in_order:
        return "success"
    done_at = row.done_at or []
    switches = dict((step, t) for step, t in row.switches or [])
    for step in range(len(goals) - 1):  # the switch has to judge every step but the last
        env_done = done_at[step] if step < len(done_at) else None
        switch = switches.get(step)
        if switch is not None and (env_done is None or switch < env_done):
            return "switch_error"  # moved on too early, the env still waits for the old goal
        if env_done is not None and switch is None:
            return "switch_error"  # the goal was done, DynaGuide never moved on
        if env_done is None:
            break
    if row.failure is not None:
        return "cutoff"
    current = int(row.steps_completed)
    behavior = goals[current]
    earlier = [name for events in (row.events or [])[:current] for _, name in events]
    return "done_early" if behavior in earlier else "out_of_time"


def failures_table(episodes):
    rows = list()
    for task, goals in CHAINS.items():
        data = episodes[(episodes.task == task) & (episodes.method == "guided") & (episodes.source == "log")]
        counts = Counter(classify_failure(row, goals) for row in data.itertuples())
        row = {"Chain" : STYLE["chains"][task], "chain" : task, "Episodes" : len(data)}
        for outcome in STYLE["outcomes"]:
            row[label("outcomes", outcome)] = counts.get(outcome, 0) / len(data) if len(data) else None
        for outcome in STYLE["outcomes"]:
            row[f"n {outcome}"] = counts.get(outcome, 0)
        rows.append(row)
    return pd.DataFrame(rows)


def over_time_table(episodes, task, step = 10):
    """Share of episodes with every goal reached (any order) by each env step, from the replays."""
    horizon = 450 * len(CHAINS[task])
    grid = list(range(0, horizon + 1, step))
    table = {"Env step" : grid}
    for method in METHODS:
        data = episodes[(episodes.task == task) & (episodes.method == method) & episodes.length.notna()]
        if len(data) == 0:
            table[label("methods", method)] = [None] * len(grid)
            continue
        times = np.array([np.inf if t is None or (isinstance(t, float) and math.isnan(t)) else t for t in data.any_time])
        table[label("methods", method)] = [float(np.mean(times <= t)) for t in grid]
    return pd.DataFrame(table)


def switch_table(episodes):
    """Like the goal switch table of Multigoal guidance results.md: steps the switch had to judge, too early, missed, delay."""
    stats = defaultdict(lambda: Counter())
    delays = defaultdict(list)
    data = episodes[(episodes.method == "guided") & (episodes.source == "log") & episodes.task.isin(list(CHAINS))]
    for row in data.itertuples():
        goals = CHAINS[row.task]
        switches = dict((step, t) for step, t in row.switches or [])
        for step, goal in enumerate(goals[:-1]):
            env_done = row.done_at[step] if step < len(row.done_at) else None
            switch = switches.get(step)
            stats[goal]["judged"] += 1
            if switch is not None:
                stats[goal]["fired"] += 1
                if env_done is None or switch < env_done:
                    stats[goal]["early"] += 1
                    break  # the env still waits for this goal, the next step can't be judged
                delays[goal].append(switch - env_done)
            if env_done is not None:
                stats[goal]["env_done"] += 1
                if switch is None:
                    stats[goal]["missed"] += 1
                    break
            else:
                break
    rows = list()
    for goal in ["button_off", "switch_on", "drawer_open", "door_right"]:
        s = stats.get(goal)
        if s is None:
            continue
        relevant = s["fired"] + s["missed"]  # the switch fired, or it should have
        correct = s["fired"] - s["early"]
        rows.append({"Goal" : STYLE["goals"][goal], "goal" : goal, "Steps judged" : s["judged"], "Switch fired" : s["fired"],
                     "Env saw goal done" : s["env_done"], "Too early" : s["early"], "Missed" : s["missed"],
                     label("switch_outcomes", "correct") : correct / relevant if relevant else None,
                     label("switch_outcomes", "early") : s["early"] / relevant if relevant else None,
                     label("switch_outcomes", "missed") : s["missed"] / relevant if relevant else None,
                     "Too early, % of fired" : s["early"] / s["fired"] if s["fired"] else None,
                     "Missed, % of env done" : s["missed"] / s["env_done"] if s["env_done"] else None,
                     "Mean delay after done (env steps)" : float(np.mean(delays[goal])) if delays[goal] else None,
                     "Median delay" : float(np.median(delays[goal])) if delays[goal] else None,
                     "90th percentile delay" : float(np.percentile(delays[goal], 90)) if delays[goal] else None})
    return pd.DataFrame(rows)


def seeds_table(episodes):
    rows = list()
    for task in CHAINS:
        for method in METHODS:
            data = episodes[(episodes.task == task) & (episodes.method == method)]
            per_seed = data.groupby("seed_idx").success_any.agg(["mean", "size"])
            row = {"Chain" : STYLE["chains"][task], "Method" : STYLE["methods_short"][method],
                   "Pooled" : data.success_any.mean() if len(data) else None}
            for seed in range(5):
                enough = seed in per_seed.index and per_seed["size"].get(seed) >= STYLE["seed_min_episodes"]
                row[f"Seed {seed}"] = per_seed["mean"].get(seed) if enough else None
                row[f"n seed {seed}"] = int(per_seed["size"].get(seed)) if seed in per_seed.index else 0
            rows.append(row)
    return pd.DataFrame(rows)


def side_effects_table(episodes):
    """
    Behaviors that aren't goals of the chain, counted once per episode by one tracker from the start state for every method (the
    runs' own trackers differ: the chain tracker also sees a drawer closed again, the vanilla one can't). Per 1000 env steps, because
    episodes end at success and so have different lengths. Finished runs only.
    """
    rows = list()
    for task, goals in CHAINS.items():
        for method in METHODS:
            data = episodes[(episodes.task == task) & (episodes.method == method) & episodes.behaviors_from_start.notna()]
            unintended = [[b for b in behaviors if b not in goals and b != "no_behavior"] for behaviors in data.behaviors_from_start]
            blocks = [[b for b in u if b.endswith("_displace")] for u in unintended]
            joints = [[b for b in u if not (b.endswith("_displace") or b.endswith("_lift"))] for u in unintended]
            steps = data.length.sum()
            rows.append({"Chain" : STYLE["chains"][task], "Method" : label("methods", method), "Episodes" : len(data),
                         "Env steps" : int(steps) if len(data) else 0,
                         "Blocks pushed per 1000 steps" : 1000 * sum(map(len, blocks)) / steps if steps else None,
                         "Episodes with a block pushed" : np.mean([len(b) > 0 for b in blocks]) if len(data) else None,
                         "Other joints per 1000 steps" : 1000 * sum(map(len, joints)) / steps if steps else None,
                         "Most common" : ", ".join(f"{k} {v}" for k, v in Counter(b for u in unintended for b in u).most_common(4))})
    return pd.DataFrame(rows)


def end_state_table(episodes):
    rows = list()
    for task, goals in CHAINS.items():
        for method in METHODS:
            data = episodes[(episodes.task == task) & (episodes.method == method) & episodes.final.notna()]
            n = len(data)
            holds = int(sum(bool(v) for v in data.end_holds))
            reached = int(sum(bool(v) for v in data.success_any))
            undone = Counter(goal for final, success in zip(data.final, data.success_any) if success
                             for goal in goals if not final[goal])
            rows.append({"Chain" : STYLE["chains"][task], "Method" : STYLE["methods_short"][method], "Episodes" : n,
                         "Reached, all goals still hold at the end" : holds / n if n else None,
                         "Reached, but a goal was undone by the end" : (reached - holds) / n if n else None,
                         "Undone goals" : ", ".join(f"{STYLE['goals'][g]} {c}" for g, c in undone.most_common())})
    return pd.DataFrame(rows)


def status_table(runs):
    table = runs.copy()
    table["Chain / goal"] = [STYLE["chains"].get(t, STYLE["goals"].get(t, t)) for t in table.task]
    table["Method"] = [label("methods", m) for m in table.method]
    return table[["group", "experiment", "Chain / goal", "Method", "seed", "status", "episodes", "planned"]].rename(
        columns = {"group" : "Folder", "experiment" : "Experiment", "seed" : "Seed", "status" : "Status", "episodes" : "Episodes",
                   "planned" : "Planned"})

# --------------------------------------------------------------------------------------------------------------------------------
# Excel
# --------------------------------------------------------------------------------------------------------------------------------


class Book:
    """Writes the sheets: a title, a note, the tables at fixed cells, the charts to the right of them."""

    def __init__(self, path, charts):
        import xlsxwriter
        self.wb = xlsxwriter.Workbook(path, {"nan_inf_to_errors" : True})
        self.charts = charts
        f = STYLE["font"]
        self.fmt = {
            "title" : self.wb.add_format({"font_name" : f, "bold" : True, "font_size" : 14}),
            "note" : self.wb.add_format({"font_name" : f, "italic" : True, "font_color" : STYLE["muted_text_color"]}),
            "head" : self.wb.add_format({"font_name" : f, "bold" : True, "bottom" : 1, "text_wrap" : True, "valign" : "bottom"}),
            "text" : self.wb.add_format({"font_name" : f}),
            "pct" : self.wb.add_format({"font_name" : f, "num_format" : "0.0%"}),
            "num" : self.wb.add_format({"font_name" : f, "num_format" : "0"}),
            "dec" : self.wb.add_format({"font_name" : f, "num_format" : "0.0"}),
            "p" : self.wb.add_format({"font_name" : f, "num_format" : "0.0E+00"}),
        }

    def sheet(self, name, title, note):
        ws = self.wb.add_worksheet(name)
        ws.write(0, 0, title, self.fmt["title"])
        ws.write(1, 0, note, self.fmt["note"])
        ws.set_column(0, 0, 30)
        ws.set_column(1, 30, 14)
        return ws

    def table(self, ws, df, row, col = 0, formats = None):
        """Writes df with its header at (row, col). Returns the cell range of each column: {column: (first_row, last_row, col)}."""
        formats = formats or {}
        ranges = dict()
        for j, name in enumerate(df.columns):
            ws.write(row, col + j, name, self.fmt["head"])
            kind = formats.get(name, "pct" if df[name].dtype == float else "text")
            for i, value in enumerate(df[name].tolist()):
                ws.write(row + 1 + i, col + j, cell(value), self.fmt[kind])
            ranges[name] = (row + 1, row + len(df), col + j)
        ws.set_row(row, 45)
        return ranges

    def close(self):
        self.wb.close()

    # ---- chart helpers ----

    def text_font(self, size, bold = False, color = None):
        return {"name" : STYLE["font"], "size" : size, "bold" : bold, "color" : color or STYLE["text_color"]}

    def base_chart(self, kind, subtype = None, title = None, y_title = None, x_title = None, y_percent = True, y_max = 1.0):
        options = {"type" : kind}
        if subtype:
            options["subtype"] = subtype
        chart = self.wb.add_chart(options)
        chart.set_size({"width" : STYLE["chart_width"], "height" : STYLE["chart_height"]})
        if title:
            chart.set_title({"name" : title, "name_font" : self.text_font(STYLE["title_size"], True), "overlay" : False})
        else:
            chart.set_title({"none" : True})
        chart.set_chartarea({"border" : {"none" : True}, "fill" : {"color" : "#ffffff"}})
        chart.set_plotarea({"border" : {"none" : True}})
        value_axis = {"num_font" : self.text_font(STYLE["label_size"], color = STYLE["muted_text_color"]),
                      "line" : {"none" : True}, "major_tick_mark" : "none",
                      "major_gridlines" : {"visible" : True, "line" : {"color" : STYLE["grid_color"], "width" : 0.75}}}
        if y_percent:
            value_axis.update({"min" : 0, "max" : y_max, "major_unit" : 0.2 if y_max >= 0.6 else 0.1, "num_format" : "0%"})
        if y_title:
            value_axis["name"] = y_title
            value_axis["name_font"] = self.text_font(STYLE["axis_title_size"], color = STYLE["muted_text_color"])
        category_axis = {"num_font" : self.text_font(STYLE["label_size"]), "line" : {"color" : STYLE["axis_color"]},
                         "major_tick_mark" : "none"}
        if x_title:
            category_axis["name"] = x_title
            category_axis["name_font"] = self.text_font(STYLE["axis_title_size"], color = STYLE["muted_text_color"])
        if kind == "bar":  # horizontal bars: the value axis is x
            chart.set_x_axis(value_axis)
            chart.set_y_axis({**category_axis, "reverse" : True, "crossing" : "max"})  # first row on top, values axis below
        else:
            chart.set_y_axis(value_axis)
            chart.set_x_axis(category_axis)
        if STYLE["legend_position"] == "none":
            chart.set_legend({"none" : True})
        else:
            chart.set_legend({"position" : STYLE["legend_position"], "font" : self.text_font(STYLE["legend_size"])})
        return chart

    def value_labels(self, num_format = "0%", position = "outside_end", color = None):
        if not STYLE["value_labels"]:
            return None
        return {"value" : True, "num_format" : num_format, "position" : position,
                "font" : self.text_font(STYLE["value_label_size"], color = color or STYLE["text_color"])}

    def insert(self, ws, chart, row, col):
        if self.charts:
            ws.insert_chart(row, col, chart, {"x_offset" : 10, "y_offset" : 10})


def ref(ws_name, first_row, last_row, col, last_col = None):
    return [ws_name, first_row, col, last_row, col if last_col is None else last_col]


def write_workbook(path, episodes, runs, charts = True):
    book = Book(path, charts)
    stamp = f"Data of {pd.Timestamp.now():%Y-%m-%d %H:%M}, {int((runs.status == 'done').sum())} of {len(runs)} runs done, " \
            f"{int((runs.status == 'running').sum())} still running (their episodes so far are included)."

    # ---- README ----
    ws = book.wb.add_worksheet("README")
    ws.set_column(0, 0, 150)
    lines = [("Final runs: tables and charts", "title"), (stamp, "note"), ("", "text"),
             ("Each sheet holds the table a chart is drawn from (top left) and the chart. Click a chart to restyle it (colors, titles, "
              "fonts); copy it into PowerPoint with Paste > Keep Source Formatting.", "text"),
             ("Redraw with new data: conda activate ml, cd DynaGuide-main, python dynaguide_scripts/analyze_final_results.py. "
              "Colors, titles and labels for every regeneration are in STYLE at the top of that script.", "text"),
             ("Keep a workbook restyled by hand: run with --data-only and copy each sheet's table from final_results_data.xlsx onto the "
              "same cells here; the charts follow the cells.", "text"), ("", "text"),
             ("Methods", "title"),
             (f"{label('methods', 'base')}: the diffusion policy alone, scored like the chain.", "text"),
             (f"{label('methods', 'vanilla_end')}: DynaGuide as published, guided by images of the final state only (the conditions of "
              "the last step), no goal switch.", "text"),
             (f"{label('methods', 'vanilla_all')}: DynaGuide as published, guided by the images of every goal at once, no goal switch.",
              "text"),
             (f"{label('methods', 'guided')}: one goal's images at a time; the visual goal switch moves on when the goal is seen done.",
              "text"),
             ("All methods start from the same scenes (same seeds), up to 450 env steps per goal (1350 for three goals, 900 for two).",
              "text"), ("", "text"),
             ("Success rules", "title"),
             ("Any order (headline): every goal of the chain happened during the episode, in any order. The ablations' own rule, the "
              "lenient one.", "text"),
             ("In order: the chain rule, every goal in its turn (for the ablations from replaying their states through the chain's "
              "tracker).", "text"),
             ("End state holds: reached (any order) and every goal still holds in the last state of the episode.", "text"),
             ("Episodes of runs that are still going come from their console.txt: they count for the any-order rate, the per-goal "
              "rates and the in-order rate of our chains, not for the time, end-state and failure analyses (no rollout file yet).",
              "text")]
    for i, (text, kind) in enumerate(lines):
        ws.write(i, 0, text, book.fmt[kind])

    # ---- 1 Headline ----
    head = headline_table(episodes)
    ws = book.sheet("1 Headline", STYLE["titles"]["headline"],
                    "Share of episodes that count under each rule. Main rule: every goal done in its turn and all still done at the end "
                    "of the episode. Paper switch rule: the switch counts when its light turns on (half way) instead of at 80%, which is "
                    "when our visual goal switch moves on; replayed from the same rollouts, a lower bound.")
    def block(metric, suffix = ""):
        wide = head.pivot(index = "chain", columns = "method", values = metric + suffix).reindex(index = list(CHAINS), columns = METHODS)
        wide.columns = [label("methods", m) for m in wide.columns]
        wide.insert(0, "Chain", [STYLE["chains"][t] for t in wide.index])
        return wide.reset_index(drop = True)
    charts = [("In order, all still done at the end", STYLE["titles"]["headline"]),
              ("In order, all still done at the end (paper switch rule)", STYLE["titles"]["headline_paper"]),
              ("Any order", STYLE["titles"]["headline_any"])]
    row = 3
    for number, (metric, title) in enumerate(charts):
        ws.write(row, 0, metric, book.fmt["title"])
        r_rate = book.table(ws, block(metric), row + 1)
        r_minus = book.table(ws, block(metric, ": CI minus").rename(columns = {"Chain" : "CI minus"}), row + 6)
        r_plus = book.table(ws, block(metric, ": CI plus").rename(columns = {"Chain" : "CI plus"}), row + 11)
        chart = book.base_chart("column", title = title, y_title = "Episodes that count")
        first, last, cat_col = r_rate["Chain"]
        for method in METHODS:
            name = label("methods", method)
            series = {"name" : name, "categories" : ref("1 Headline", first, last, cat_col),
                      "values" : ref("1 Headline", *r_rate[name]), "fill" : {"color" : STYLE["methods"][method]["color"]},
                      "border" : {"color" : "#ffffff", "width" : 1}, "gap" : STYLE["gap"], "overlap" : -5}
            if book.value_labels():
                series["data_labels"] = book.value_labels()
            if STYLE["error_bars"]:
                series["y_error_bars"] = {"type" : "custom", "plus_values" : ref("1 Headline", *r_plus[name]),
                                          "minus_values" : ref("1 Headline", *r_minus[name]), "end_style" : 1,
                                          "line" : {"color" : "#595959", "width" : 1}}
            chart.add_series(series)
        book.insert(ws, chart, 3 + number * 27, 8)
        row += 17
    summary = head[["Chain", "Method"] + list(METRICS)]
    book.table(ws, summary, 85)
    detail = head.drop(columns = ["chain", "method"])
    book.table(ws, detail, 85 + len(summary) + 4,
               formats = {**{c : "num" for c in detail.columns if c.endswith(": episodes") or c == "Seeds with data"},
                          **{c : "p" for c in detail.columns if c.endswith("Fisher p vs ours")}})

    # ---- 2 Goals ----
    goals = goals_table(episodes)
    ws = book.sheet("2 Goals", "How often each goal was reached, by method",
                    "Share of episodes in which the goal happened at any point. The baselines reach some single goals as often as ours, "
                    "but rarely all goals in the same episode, which is what a chain needs (last group of bars = the headline success). "
                    "'Shown done': in how many goal image sets the goal is done, what 'all goals at once' guides towards.")
    row = 3
    for number, (task, task_goals) in enumerate(CHAINS.items()):
        part = goals[goals.chain == task].copy()
        if STYLE["goal_label_with_condition_count"]:
            part["Goal (label)"] = [f"{g} (shown done in {s} goal sets)" if s else g for g, s in
                                    zip(part.Goal, part["Shown done in goal sets (all at once)"])]
        else:
            part["Goal (label)"] = part.Goal
        cols = ["Goal (label)"] + [label("methods", m) for m in METHODS] + ["Shown done in goal sets (all at once)"] + \
               [f"n {m}" for m in METHODS]
        ws.write(row, 0, STYLE["chains"][task], book.fmt["title"])
        ranges = book.table(ws, part[cols].reset_index(drop = True), row + 1, formats = {f"n {m}" : "num" for m in METHODS})
        chart = book.base_chart("column", title = STYLE["titles"]["goals"].format(chain = STYLE["chains"][task]),
                                y_title = "Episodes in which the goal happened")
        first, last, cat_col = ranges["Goal (label)"]
        for method in METHODS:
            name = label("methods", method)
            series = {"name" : name, "categories" : ref("2 Goals", first, last, cat_col), "values" : ref("2 Goals", *ranges[name]),
                      "fill" : {"color" : STYLE["methods"][method]["color"]}, "border" : {"color" : "#ffffff", "width" : 1},
                      "gap" : STYLE["gap"], "overlap" : -5}
            if book.value_labels():
                series["data_labels"] = book.value_labels()
            chart.add_series(series)
        book.insert(ws, chart, 3 + number * 27, 12)
        row += len(task_goals) + 5
    book.table(ws, goals.drop(columns = ["chain", "goal"]), row + 2, formats = {f"n {m}" : "num" for m in METHODS})

    # ---- 3 Single vs chain ----
    single = single_vs_chain_table(episodes)
    ws = book.sheet("3 Single vs chain", STYLE["titles"]["single_vs_chain"],
                    f"Of the episodes in which the step started (every goal before it done): share done within {GOAL_BUDGET} env steps of "
                    "the start of the step. 'alone' = the first goal of a chain (or the drawer's own run), which is that goal alone.")
    rows = list()  # one row per bar: base policy alone, guidance alone, guidance after the goals before it
    for r in single.itertuples():
        if r.Context == "alone":
            rows.append({"Label" : f"{r.Goal}: alone, no guidance", "base" : single.loc[r.Index, "Base policy: rate"]})
            rows.append({"Label" : f"{r.Goal}: alone, guided", "alone" : single.loc[r.Index, "Ours: rate"]})
        else:
            rows.append({"Label" : f"{r.Goal}: {r.Context}, guided", "chain" : single.loc[r.Index, "Ours: rate"]})
    kinds = STYLE["single_vs_chain"]
    bars = pd.DataFrame(rows).reindex(columns = ["Label", "base", "alone", "chain"])
    bars.columns = ["Label"] + [kinds[k]["label"] for k in ["base", "alone", "chain"]]
    ranges = book.table(ws, bars, 3)
    detail = single.drop(columns = ["goal"])
    book.table(ws, detail, 3 + len(bars) + 4, formats = {c : "num" for c in detail.columns if "started" in c or "done within" in c})
    chart = book.base_chart("bar", title = STYLE["titles"]["single_vs_chain"], y_title = f"Done within {GOAL_BUDGET} env steps")
    first, last, cat_col = ranges["Label"]
    for kind, spec in kinds.items():
        series = {"name" : spec["label"], "categories" : ref("3 Single vs chain", first, last, cat_col),
                  "values" : ref("3 Single vs chain", *ranges[spec["label"]]), "fill" : {"color" : spec["color"]},
                  "border" : {"color" : "#ffffff", "width" : 1}, "gap" : 35, "overlap" : 100}  # one bar per row
        if book.value_labels():
            series["data_labels"] = book.value_labels()
        chart.add_series(series)
    chart.set_size({"width" : STYLE["chart_width"], "height" : int(STYLE["chart_height"] * 1.3)})
    book.insert(ws, chart, 3, 6)

    # ---- 4 Failures ----
    fails = failures_table(episodes)
    ws = book.sheet("4 Failures", STYLE["titles"]["failures"],
                    "Outcome of each episode of our chains (finished runs only, they have the step and switch times). A goal switch "
                    "error ends the chain: after a too-early switch the env still waits for the old goal, after a missed one the "
                    "guidance stays on the old goal.")
    ranges = book.table(ws, fails.drop(columns = ["chain"]), 3, formats = {"Episodes" : "num",
                                                                          **{f"n {o}" : "num" for o in STYLE["outcomes"]}})
    chart = book.base_chart("bar", subtype = "percent_stacked", title = STYLE["titles"]["failures"], y_title = "Episodes")
    first, last, cat_col = ranges["Chain"]
    for outcome, spec in STYLE["outcomes"].items():
        series = {"name" : spec["label"], "categories" : ref("4 Failures", first, last, cat_col),
                  "values" : ref("4 Failures", *ranges[spec["label"]]), "fill" : {"color" : spec["color"]},
                  "border" : {"color" : "#ffffff", "width" : 1.5}, "gap" : 60}
        if book.value_labels() and outcome == "success":
            series["data_labels"] = book.value_labels(position = "center", color = "#ffffff")
        chart.add_series(series)
    book.insert(ws, chart, 9, 0)

    # ---- 5 Over time ----
    ws = book.sheet("5 Over time", "Success over the episode",
                    "Share of episodes with every goal reached (any order) by each env step; finished runs only. Gridlines every "
                    f"{GOAL_BUDGET} steps, the budget per goal.")
    col = 0
    for number, task in enumerate(CHAINS):
        table = over_time_table(episodes, task)
        ws.write(3, col, STYLE["chains"][task], book.fmt["title"])
        ranges = book.table(ws, table, 4, col, formats = {"Env step" : "num"})
        chart = book.base_chart("scatter", subtype = "straight", title = STYLE["titles"]["over_time"].format(chain = STYLE["chains"][task]),
                                y_title = "Episodes with every goal reached", x_title = "Env steps")
        chart.set_x_axis({"min" : 0, "max" : int(table["Env step"].max()), "major_unit" : GOAL_BUDGET,
                          "num_font" : book.text_font(STYLE["label_size"], color = STYLE["muted_text_color"]),
                          "name" : "Env steps", "name_font" : book.text_font(STYLE["axis_title_size"], color = STYLE["muted_text_color"]),
                          "line" : {"color" : STYLE["axis_color"]}, "major_tick_mark" : "none",
                          "major_gridlines" : {"visible" : True, "line" : {"color" : STYLE["grid_color"], "width" : 0.75}}})
        x_first, x_last, x_col = ranges["Env step"]
        for method in METHODS:
            name = label("methods", method)
            if table[name].isna().all():
                continue
            chart.add_series({"name" : name, "categories" : ref("5 Over time", x_first, x_last, x_col),
                              "values" : ref("5 Over time", *ranges[name]), "marker" : {"type" : "none"},
                              "line" : {"color" : STYLE["methods"][method]["color"], "width" : 2.25}})
        book.insert(ws, chart, 3 + number * 27, 19)
        col += len(METHODS) + 2

    # ---- 6 Goal switch ----
    switch = switch_table(episodes)
    ws = book.sheet("6 Goal switch", STYLE["titles"]["switch"],
                    "Our chains, finished runs. Every goal but the last of a chain, as long as the switch had to judge it (the first goal, "
                    "or a later one after a correct switch). Shares of the steps where the switch fired or should have.")
    ranges = book.table(ws, switch.drop(columns = ["goal"]), 3,
                        formats = {"Steps judged" : "num", "Switch fired" : "num", "Env saw goal done" : "num", "Too early" : "num",
                                   "Missed" : "num", "Mean delay after done (env steps)" : "dec", "Median delay" : "dec",
                                   "90th percentile delay" : "dec"})
    chart = book.base_chart("bar", subtype = "percent_stacked", title = STYLE["titles"]["switch"], y_title = "Steps")
    first, last, cat_col = ranges["Goal"]
    for outcome, spec in STYLE["switch_outcomes"].items():
        series = {"name" : spec["label"], "categories" : ref("6 Goal switch", first, last, cat_col),
                  "values" : ref("6 Goal switch", *ranges[spec["label"]]), "fill" : {"color" : spec["color"]},
                  "border" : {"color" : "#ffffff", "width" : 1.5}, "gap" : 60}
        if book.value_labels() and outcome == "correct":
            series["data_labels"] = book.value_labels(num_format = "0.0%", position = "center", color = "#ffffff")
        chart.add_series(series)
    book.insert(ws, chart, 3 + len(switch) + 3, 0)

    # ---- 7 Seeds ----
    seeds = seeds_table(episodes)
    ws = book.sheet("7 Seeds", STYLE["titles"]["seeds"], "Success (any order) of each seed's 100 rollouts. Each seed starts from other "
                    "scenes; the spread shows how much the result depends on them.")
    seeds_chart = seeds.copy()
    seeds_chart.loc[seeds_chart.Chain.duplicated(), "Chain"] = None  # outer category label only on the first row of a chain
    ranges = book.table(ws, seeds_chart, 3, formats = {f"n seed {s}" : "num" for s in range(5)})
    chart = book.base_chart("column", title = STYLE["titles"]["seeds"], y_title = "Episodes with every goal reached")
    cats = ref("7 Seeds", ranges["Chain"][0], ranges["Chain"][1], ranges["Chain"][2], ranges["Method"][2])
    points = [{"fill" : {"color" : STYLE["methods"][m]["color"]}, "border" : {"color" : "#ffffff"}} for _ in CHAINS for m in METHODS]
    chart.add_series({"name" : "Pooled", "categories" : cats, "values" : ref("7 Seeds", *ranges["Pooled"]), "points" : points,
                      "gap" : 40})
    line = book.wb.add_chart({"type" : "line"})
    for seed in range(5):
        line.add_series({"name" : f"Seed {seed}", "categories" : cats, "values" : ref("7 Seeds", *ranges[f"Seed {seed}"]),
                         "line" : {"none" : True},
                         "marker" : {"type" : "circle", "size" : 6, "fill" : {"color" : STYLE["seed_marker_color"]},
                                     "border" : {"color" : "#ffffff", "width" : 0.75}}})
    chart.combine(line)
    chart.set_legend({"none" : True})
    chart.set_x_axis({"num_font" : book.text_font(STYLE["label_size"] - 1), "line" : {"color" : STYLE["axis_color"]},
                      "major_tick_mark" : "none"})
    book.insert(ws, chart, 3, 15)

    # ---- 8 Side effects ----
    side = side_effects_table(episodes)
    ws = book.sheet("8 Side effects", STYLE["titles"]["side_effects"],
                    "Blocks moved by the robot (> 1 cm), each block counted once per episode, per 1000 env steps; one tracker from the "
                    "start state for every method (finished runs). Other joints that aren't goals are in the table.")
    wide = side.pivot(index = "Chain", columns = "Method", values = "Blocks pushed per 1000 steps")
    wide = wide.reindex(index = [STYLE["chains"][t] for t in CHAINS], columns = [label("methods", m) for m in METHODS]).reset_index()
    ranges = book.table(ws, wide, 3, formats = {label("methods", m) : "dec" for m in METHODS})
    book.table(ws, side, 32, formats = {"Episodes" : "num", "Env steps" : "num", "Blocks pushed per 1000 steps" : "dec",
                                       "Other joints per 1000 steps" : "dec"})
    chart = book.base_chart("column", title = STYLE["titles"]["side_effects"], y_title = "Per 1000 env steps", y_percent = False)
    first, last, cat_col = ranges["Chain"]
    for method in METHODS:
        name = label("methods", method)
        series = {"name" : name, "categories" : ref("8 Side effects", first, last, cat_col), "values" : ref("8 Side effects", *ranges[name]),
                  "fill" : {"color" : STYLE["methods"][method]["color"]}, "border" : {"color" : "#ffffff", "width" : 1},
                  "gap" : STYLE["gap"], "overlap" : -5}
        if book.value_labels():
            series["data_labels"] = book.value_labels(num_format = "0.0")
        chart.add_series(series)
    book.insert(ws, chart, 3, 7)

    # ---- 9 End state ----
    end = end_state_table(episodes)
    ws = book.sheet("9 End state", STYLE["titles"]["end_state"],
                    "Episodes with every goal reached (any order), split by whether every goal still holds in the last state "
                    "(finished runs). An episode ends when its chain is done, so an undone goal was undone before the last goal.")
    end_chart = end.copy()
    end_chart.loc[end_chart.Chain.duplicated(), "Chain"] = None
    ranges = book.table(ws, end_chart, 3, formats = {"Episodes" : "num"})
    chart = book.base_chart("column", subtype = "stacked", title = STYLE["titles"]["end_state"], y_title = "Episodes")
    cats = ref("9 End state", ranges["Chain"][0], ranges["Chain"][1], ranges["Chain"][2], ranges["Method"][2])
    for name, color in [("Reached, all goals still hold at the end", STYLE["methods"]["guided"]["color"]),
                        ("Reached, but a goal was undone by the end", "#ec4647")]:
        chart.add_series({"name" : name, "categories" : cats, "values" : ref("9 End state", *ranges[name]),
                          "fill" : {"color" : color}, "border" : {"color" : "#ffffff", "width" : 1}, "gap" : 40})
    chart.set_x_axis({"num_font" : book.text_font(STYLE["label_size"] - 1), "line" : {"color" : STYLE["axis_color"]},
                      "major_tick_mark" : "none"})
    book.insert(ws, chart, 3, 8)

    # ---- 10 Status ----
    ws = book.sheet("10 Status", "Which runs are in", stamp)
    book.table(ws, status_table(runs), 3, formats = {"Seed" : "num", "Episodes" : "num", "Planned" : "num"})

    book.close()
    return {"headline" : head, "goals" : goals, "single" : single, "failures" : fails, "switch" : switch, "seeds" : seeds,
            "side" : side, "end" : end}


def print_summary(tables, runs):
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    head = tables["headline"]
    print("\nRuns:", Counter(runs.status))
    print("\nHeadline, every success rule:")
    print(head[["Chain", "Method"] + list(METRICS) + ["In order, all still done at the end: episodes"]].round(3).to_string(index = False))
    print("\nFailures of our chains:")
    print(tables["failures"].drop(columns = ["chain"]).round(3).to_string(index = False))
    print("\nGoal switch:")
    print(tables["switch"].drop(columns = ["goal"]).round(3).to_string(index = False))


def main():
    global RESULTS
    parser = argparse.ArgumentParser(description = __doc__.split("\n\n")[0])
    parser.add_argument("--data-only", action = "store_true", help = "write final_results_data.xlsx (tables only) instead of the charts")
    parser.add_argument("--results", default = RESULTS, help = "folder with the final run folders")
    parser.add_argument("--out", default = OUT, help = "output folder")
    args = parser.parse_args()
    RESULTS = args.results
    os.makedirs(args.out, exist_ok = True)
    episodes, runs = collect(os.path.join(args.out, "cache"))
    name = "final_results_data.xlsx" if args.data_only else "final_results.xlsx"
    path = os.path.join(args.out, name)
    tables = write_workbook(path, episodes, runs, charts = not args.data_only)
    episodes.drop(columns = ["events"]).to_pickle(os.path.join(args.out, "episodes.pkl"))  # for own analyses
    print_summary(tables, runs)
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
