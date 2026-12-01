# Multi-goal guidance: results

Results of the multi-goal DynaGuide runs in CALVIN, as of 2026-11-30. Every number is re-scored with the success rules below from the
saved states, so runs made under older rules are comparable. Run folders are in `results/` (older ones in `results/Nov/`).

## Setup and rules

- **Agent / guidance:** `base_policy_300.pth`, `dynamics_model_5900.pth`.
- **Goal switch:** visual, on DINOv2 patch tokens (`patches`, margin 0.6, tolerance 0.05, patience 10). It only compares the patches that
  differ between a condition and its "before" twin, so the arm and the rest of the scene are ignored.
- **Success (env check, `core/calvin_behaviors.py`, `DONE`):**

  | Behavior | Done at | Share of the way |
  |---|---|---|
  | door_right / door_left | ≤ 0.035 / ≥ 0.245 | 87.5% |
  | drawer_open / drawer_close | ≥ 0.15 / ≤ 0.025 | 75% / 87.5% |
  | switch_on / switch_off | ≥ 0.0704 / ≤ 0.0176 | **80%** (since 2026-11-30, was 87%) |
  | button, light, blocks | as before | |

  A step only counts if its joint moved at most 25% of its way before the step started.
- **Random scenes (long runs):** at each reset, the joints the task doesn't fix are at a random end and the three blocks lie somewhere on
  the table. The conditions were 3 robot poses rendered in 4 random scenes = 12 per step (`make_task.py`, `random_scenes`). Since
  2026-11-30 the default is 5 poses in 5 random scenes = 25 per step; the long runs above used 3 × 4. Since 2026-12-01 the blocks lie
  anywhere like in CALVIN and the paper (see "Door: paper setup vs long-run setup"); the long runs above had them on the table only.

## Long runs (800 steps, random scenes)

5 × 100 guided rollouts per chain (seeds 0–4), 100 of the base policy. `results/long_runs_1`, `results/long_runs_2`.

| Chain | Guided | Base policy |
|---|---|---|
| button → drawer → switch | **274/500 = 54.8%** | 2/100 |
| switch → button → drawer | **260/500 = 52.0%** | 3/100 |
| door → drawer | **115/500 = 23.0%** | 0/100 |
| button → grip blue | **12/500 = 2.4%** | 3/100 |

With the old 87% switch rule, the two switch chains were 46.8% and 41.4%. The switch step is the only change.

Steps reached (guided, cumulative):

| Chain | Step 1 | Step 2 | Step 3 |
|---|---|---|---|
| button → drawer → switch | button 465 (93%) | drawer 446 (96% of 465) | switch 274 (61% of 446) |
| switch → button → drawer | switch 347 (69%) | button 282 (81% of 347) | drawer 260 (92% of 282) |
| door → drawer | door 179 (36%) | drawer 115 (64% of 179) | |
| button → grip | button 471 (94%) | grip 12 (3% of 471) | |

**Goal switch:**
- Too early: 0 on drawer and door, 14 on button_off (1.1%), 55 on switch_on. Missed: 5 button, 21 drawer, 30 door; the missed doors
  were often late, close to the horizon. Full table in "Goal switch: false positives and negatives".
- On switch_on, it often switches at about 81% of the way, when the light turns on. That is why the rule was moved to 80%.

## Each goal alone vs inside the chains

The first step of every long-run chain is that goal alone in the long-run setup: same scenes, conditions, rules and horizon.

| Goal | Alone, guided | Alone, base policy | Inside the chains (of the rollouts that reached the step) | Chains |
|---|---|---|---|---|
| button off | **94%** (936/1000) | 51% (101/200) | after switch: 81% | 54.8%, 52.0%, 2.4% |
| switch on | **69%** (347/500) | 25% (25/100) | after button + drawer: 61% | 54.8%, 52.0% |
| door right | **36%** (179/500) | 5% (5/100) | – | 23.0% |
| drawer open | **98%** (196/200)* | 56% (56/100)* | after button 96%, after switch + button 92%, after door 64% | 54.8%, 52.0%, 23.0% |
| grip blue | **4%** (8/200)* | 12% (12/100)* | after button: 3% | 2.4% |

\* `results/long_runs_singles`: same setup, but with the new 5 × 5 conditions (the other rows used 3 × 4).

Without the long-run setup (not comparable, for reference only):
- drawer_open alone in random scenes, 400 steps, 20 rollouts: 17/20.
- door_right in the paper setup, 400 steps: 42–44% with our rule, 60–66% with the paper's rule (see "Comparison with the paper").
- First step of the fixed-scene chain door_switch_button, 800 steps: 15/20 (75%). Only 25% of those within 400 steps.

The first single-goal runs (`results/Nov/singe_goal/experiments_first_*`, 10 rollouts, 250 steps) can't be compared:
- they used an older rule that ended an episode once the drawer was about half open, so the drawer re-scores to 0;
- they used button on instead of button off, and other conditions.

**What it shows:**
- **Chain ≈ product of the single steps.**
  - button → drawer → switch: 0.94 × ~0.9 × 0.69 ≈ 55–60%, actual 54.8%.
  - switch → button → drawer: 0.69 × 0.94 × ~0.9 ≈ 55–60%, actual 52.0%.
  - Chaining itself costs little; the weak single goals (switch, door) set the limit.
- **Exceptions:**
  - The button after the switch drops from 94% to 81%.
  - The drawer after the door drops to 64%: the goal switch missed 30 finished doors, and time ran out in others.
- **Grip:** fails on its own too (4% alone, 3% after the button), so it isn't a chaining problem. Guidance makes it worse than the
  base policy, see below.

## Grip alone: guided worse than the base policy

grip_blue alone, blue at a fixed spot at the right of the table, red and pink random on the table, scale 5, alpha 30, 800 steps.

| | Guided (200) | Base (100) |
|---|---|---|
| Success (blue held) | **8 (4%)** | **12 (12%)** — Fisher p = 0.013 |
| Gripper reaches the grip pose (within 3 cm of a condition's TCP) | 167 (84%) | 84 (84%) |
| ... and the gripper is already **closed** when it gets there | **99/167 (59%)** | 32/84 (38%) — p = 0.002 |
| Blue lifted > 1 cm after reaching the pose with blue still in place | 4 | 5 |
| Median TCP distance to the grip pose over the episode | 0.10 m | 0.16 m |
| First block touched: red or pink / blue | 170 / 25 | 75 / 14 |

- **The guidance gets the arm there, the grasp fails.** Guided rollouts spend more time near the grip pose than the base policy, but
  arrive with a closed gripper more often. A closed gripper can't take the block.
- **Why closed:** every condition is the last frame of a grip, with the gripper closed (gripper action −1 in all 25, the proprio says
  closed too), and the condition embedding repeats that last action over the whole 16-step chunk. The guidance gradient also acts on the
  gripper dimension of the actions, so it pulls the gripper shut on the way, about 6 cm before the block. Closed-gripper commands overall:
  40–43% guided vs 29–34% base.
- **Wrong blocks are no different from the base policy:** red/pink are touched first in about 87% of the guided and 84% of the base
  rollouts, and the guidance doesn't push them towards their places in the conditions (ended closer in 83 of 263 moves, base 47 of 120).
- **Clutter in the conditions:** in 14 of the 25 conditions, red or pink lies within 10 cm of the blue block. All 8 guided successes are
  in scenes where another block lies within 10 cm of blue (8/90 vs 0/110, p = 0.001). This fits the door test: the guidance works best
  when the scene looks like a condition. Only 8 successes, so this is a hint, not proof.
- **The drawer works:** guided 98% vs base 56%. An articulated goal is a large visual change with an open gripper at the end; the grip
  goal is a small change (the block 1–2 cm up) with a gripper state change.

**What follows:** guiding towards a final-frame image doesn't work for grasping, because the image also tells the gripper to be closed.
Options, cheapest first:
1. Don't guide the gripper dimension (zero the gradient on it), let the policy decide when to close. A small code change, testable on
   grip_blue alone.
2. A pre-grasp step: first guide to "open gripper above/around blue" conditions, then switch to the grip conditions.
3. Lower scale than 5 (the earlier grip sweeps used block-only scenes, 200 steps; not comparable).

## Block displacement as a goal (evaluated, not run)

The paper's block experiment (first commit: `blue_lift.json`, `analyze_calvin_touch.py`): conditions are 80 dataset frames of the cube
being lifted, cubes on the table only, 400 steps, and a rollout counts if the **first** block the gripper moves (> 1 mm, gripper within
10 cm) is the target color.

- **Detection:** the env check of a displaced block (moved > 1 cm with the gripper within 10 cm) is reliable. The visual switch is not:
  where the block ends up is arbitrary and the change is small, so a "displaced" condition can't be matched with a before twin. So
  displacement only works as the last goal of a chain.
- **Our grip runs, scored the paper's way (first block touched within 450 steps):**

  | | Blue first | Red / pink first | Blue moved by the robot at all |
  |---|---|---|---|
  | grip_blue alone, guided (200) | 28 (14%) | 167 | 46 (23%) |
  | grip_blue alone, base (100) | 20 (20%) | 69 | 34 (34%) |
  | button → grip, grip step, guided (471) | 53 (11%) | 381 | 89 (19%) |

  Guidance doesn't steer towards the blue block; it does slightly worse than the base policy, below one in three.
- **So no displacement run with these conditions.** It would need conditions like the paper's (lift/touch frames of the target cube from
  the dataset, not our grip poses with a fixed blue spot) and its own test first. Blocks also get moved by accident often (the base
  policy moved blue in 34% of the rollouts), so success as "blue displaced" is easy to reach without guidance.

## Goal switch: false positives and negatives, before and with patches

Re-scored with today's success rules (switch_on at 80%) from the saved runs. Older switches: `results/Nov/`, the same 4 fixed-scene
chains, 20 rollouts each, same seeds (the latent switch only on drawer_button_door). Patches 0.6: the long runs (2000 guided rollouts)
and the homing test (180).

- **Steps judged:** every step but the last (the last step has no switch), counted only when the switch really had to judge it: the
  first step, or a later step whose previous step was switched correctly. After a too-early switch, the env still waits for the old step,
  so the next step can never be "done" in time and would count as too early again; those knock-on cases are left out.
- **Switch fired:** in how many of the judged steps DynaGuide moved on to the next goal.
- **Too early (false positive):** fired before the env saw the step done, as a share of the switches that fired.
- **Missed (false negative):** the env saw the step done, but the switch never fired, as a share of the env-done steps.

| Switch | Runs | Steps judged | Switch fired | Too early (FP) | Env-done | Missed (FN) |
|---|---|---|---|---|---|---|
| latent (distance in latent space) | drawer_button_door | 39 | 37 | **18 (49%)** | 22 | 2 (9%) |
| peak (contrast score, whole image) | 4 chains | 123 | 112 | **57 (51%)** | 66 | 4 (6%) |
| change (object difference, arm ignored) | 4 chains | 137 | 118 | 10 (8.5%) | 111 | 1 (0.9%) |
| patches, margin 0.5 | 4 chains | 139 | 118 | 7 (5.9%) | 113 | 2 (1.8%) |
| **patches, margin 0.6 (now)** | long runs | 2808 | 2201 | **69 (3.1%)** | 2190 | **58 (2.6%)** |
| **patches, margin 0.6 (now)** | homing (drawer) | 180 | 171 | 0 | 171 | 0 |

Per behavior, patches 0.6 in the long runs:

| Behavior | Judged | Fired | Too early | Env-done | Missed |
|---|---|---|---|---|---|
| button_off | 1345 | 1227 | 14 (1.1%) | 1218 | 5 (0.4%) |
| open_drawer | 463 | 425 | 0 | 446 | 21 (4.7%) |
| switch_on | 500 | 400 | 55 (14%) | 347 | 2 (0.6%) |
| door_right | 500 | 149 | 0 | 179 | 30 (17%) |

- The latent switch failed on the button: 17 of 17 button switches were too early (the drawer was open, the button not pressed).
- The peak switch failed on the small or later goals: too early on door_right 18/20, switch_off 17/17, door_left 11/15, button_on 10/17;
  the drawer and button_off were fine.
- Patches 0.6: the remaining false positives are mostly switch_on (55 of 69): it fires when the light turns on, around 80% of the way;
  at the old 87% rule there were 127. The false negatives are mostly door (30) and drawer (21), often late, close to the horizon.
- Without leaving out the knock-on cases, the long runs give 114 too early of 2246 fired (5.1%) and 58 missed of 2190 (2.6%).

## Comparison with the paper

Paper: DynaGuide, arXiv 2506.13922 (NeurIPS 2025). Verbatim: ArticulatedParts average target success **70%**. From the appendix, read
through a summary and not checked word for word: 400 steps, 50 trials, 20 guidance conditions per task, door_right with scale 2 and
sigma 15 (the same as ours), doors and drawers count "past halfway". Per-behavior numbers of the main
experiment are only in a figure (Fig. 4); an appendix table reads door_right 0.68, drawer_open 0.60 (not checked verbatim).

**Different success rules.** The paper counts doors and drawers past halfway, switches and buttons when the light changes. The
released code (`analyze_calvin_touch.py`, first commit) counts a door or drawer after 5 cm of movement and a switch after 2 cm. Ours:
door 87.5% of the way, drawer 75%, switch 80%. The same rollouts, scored three ways:

| Door right | Ours (87.5%) | Paper text (halfway) | Released code (5 cm) |
|---|---|---|---|
| Paper setup (`results/Nov/singe_goal/doors_paper`), 400 steps, original / recombined conditions | 42% / 44% | **66% / 60%** | 74% / 66% |
| Long runs, first step, random scenes with blocks, 400 steps | 18% | 25% | 28% |
| Long runs, first step, 800 steps | 36% | 44% | 48% |
| Base policy, long runs, 800 steps | 5% | 6% | 9% |

- **The door matches the paper** in the paper setup when scored the paper's way (60–66% vs about 68%).
- **In the long runs the setup costs more than the rule:** within 400 steps, halfway is reached in 25% of the long-run doors vs 60–66% in
  the paper setup (about 40 points), while the stricter rule costs 7 points (18% vs 25%). The conditions are not the problem: all
  door conditions show the door 91–100% open, past our rule.
- **The grip isn't comparable, and grasping is beyond the paper.** The paper's block experiment (MovableObjects) counts touching or
  nudging a cube (from the summary of the paper, not checked word for word); it never grasps and holds a block. Ours needs the blue block
  held, and the analysis above shows why final-frame guidance can't do that (it closes the gripper on the way). So chained grips aren't
  a fair test of DynaGuide as published; they are left out of the final runs and kept here as a documented limitation.
- **The success rules don't change what the robot does:** the switch is visual, and in the long runs the env check never ended an
  episode early (no avoid behaviors, no step limit). It only ends an episode when the whole chain is done. Stricter rules only lower the
  reported numbers.

## Door: paper setup vs long-run setup

What differs between the door runs in the paper setup (`doors_paper`, 66% halfway in 400 steps) and the first step of door → drawer in
the long runs (25%), with the evidence from the runs we have. Scale 2 and alpha 15 are the same in both.

| | Paper setup | Long runs |
|---|---|---|
| Robot start poses | `initial_calvin_robot_states_midpoint.json`, TCP x median 0.01 | `..._right_side_midpoint.json`, TCP x median 0.14 |
| Blocks | anywhere CALVIN puts them (x −0.30 to 0.28, y −0.14 to 0.12) | only on the front table strip (x 0 to 0.35, y −0.15 to −0.03) |
| Conditions | the 20 recorded door poses | the same poses, rendered in random scenes (3 × 4 then, 5 × 5 now) |
| Other joints | random | random |

- **Start pose:** in the paper setup, starts with TCP x > 0.1 reach halfway in 33% vs 71–86% for the others (n = 12 vs 38). In the long
  runs it makes no difference (25% vs 23%). Mixed evidence.
- **Blocks in front of the door's way:** in the long runs, with no block at x < 0.1 the door reaches halfway in 42% of the rollouts, with
  one or more in 20% (n = 125 vs 375). The front table strip puts the blocks right where the arm passes.
- **Time:** in the long runs, 400 → 800 steps doubles the door (18% → 36% by our rule). The final runs use 800.

**Changed (2026-12-01): blocks anywhere, like the paper.** The paper's articulated tasks left the blocks to CALVIN's own sampler
(`initial_pos: any` in `calvin_scene_D.yaml`): each block on one of the surfaces table, slider_left, slider_right, each as likely. Only the
block-lift configs set `cubes_table_only` (first commit, `play_table_env.py`). Our random scenes now do the same, in the rollouts and in
the conditions: place `"anywhere"` (`calvin_utils.PLACE_CHOICES`), `make_task.RANDOM_BLOCK_PLACE`. The cabinet regions are our measured
ones, kept off the door and the walls. A block in the compartment the door slides over is hidden after the door step, as in CALVIN. The
long-run plans render into `long_<task>_5x5_anywhere`.

**Not changed: start poses (limitation).** The paper starts single tasks from `initial_calvin_robot_states_midpoint.json`. A chain has
one start for all its steps, and the right-side poses suit the button, switch and drawer; later steps start wherever the previous step
left the arm anyway. So the door in our chains starts further from the door than in the paper, one reason the door does worse in chains
than in the paper.

**Not changed: the door target (fully open).** Guiding or scoring towards a 60% open door would ask for something the base policy never
learned. In the CALVIN training data (`datasets/D_Split/task_D_D/training`, 66,570 frames) the door is slid right from the left end 50
times: 45 go all the way (≤ 0.035) and all 50 past halfway. The guided doors that stop short don't aim for half open either: of the 40
long-run doors past halfway but not done, 26 were pushed back left after getting close (median lowest point 0.063, 77% of the way), 8
were still moving at the end. The original code scores past the midpoint (`core/calvin_utils.py`, `check_state_difference`), so for
comparing with the paper, report the halfway rule next to ours.

## Steps per chain

The horizon is one budget for the whole chain (`"horizon": 800` in the plan), with no limit per step: the goal switch decides when a step
ends. The paper gives a single behavior 400 steps. In the long runs, 800 steps for three behaviors is about 267 per behavior:

| Chain | Success by 400 | by 600 | by 800 | Successes in steps 700–800 | Median step durations |
|---|---|---|---|---|---|
| button → drawer → switch | 118 | 209 | 274 | 32 | 154, 104, 124 |
| switch → button → drawer | 107 | 205 | 260 | 21 | 154, 133, 102 |
| door → drawer | 39 | 78 | 115 | 22 | 393, 141 |

Successes are still rising at 800 (600 → 800 adds 27–47%), and the door alone takes 393 steps at the median. 400 steps per behavior
like the paper means 1200 for the three-step chains and 800 for door → drawer.

**Decision (2026-12-01): 450 steps per goal**, a bit more than the paper's 400 for the way between goals: 1350 for the three-goal chains,
900 for door → drawer, 450 for a single goal. Plans can now set the horizon per experiment (`"horizon"` in an experiment of a
run_experiments plan), so the chain baselines get the same budget as their chain.

**Cut-off of the first goal at 800 steps** (`"max_steps": 800` on the first step of every chain task): the episode ends as a failure if
the env hasn't seen the first goal done by then. In the long runs, of the rollouts whose first goal wasn't done by 700 steps, 24%
(button), 3% (switch) and 6% (door) finished it in the next 100 steps, and no chain success had its first goal done after 600 (800
horizon). The cut-off only saves time; the chain baselines have no cut-off (no goal sequence), which can only favour them.

**Left out of the final runs:** button → grip and grip_blue alone (see "Grip alone" and "Comparison with the paper").

## Door switch margin

The door switch is the one setting that does change the rollouts. At margin 0.6 it fires on average 63 steps after the env sees the door
done (button 13, switch 15, drawer 42), and it missed 30 doors, 21 of them with more than 100 steps left. Replaying the saved switch
scores of the long runs with lower margins (exact up to the switch, which matches the real switch in 99% of the door steps):

| door_right margin | Too early | Missed (of 179 done) | Mean delay after done |
|---|---|---|---|
| 0.60 (now) | 0 | 31 | 63 steps |
| 0.55 | 1 | 24 | 54 |
| 0.50 | 2 | 19 | 42 |
| 0.45 | 4 | 17 | 30 |
| 0.40 | 6 | 12 | 23 |

A per-step margin of 0.5 on door_right would catch 12 more finished doors for 2 too early. **Decision: kept at 0.6 for every goal**, one
margin for all; the late and missed door switches stay a known cost in door chains.

<br>

---
## Chain baselines: why the first run failed

`results/baseline_all_conditions`: all three tasks stopped at start with `KeyError: 'use_neg'`. The baseline configs from
`make_chain_baselines.py` are single-goal configs without a `use_neg` key, and `run_dynaguide.py` read it as `config["use_neg"]`. Fixed
(2026-12-01) in `run_dynaguide.py` and `run_sampling_baseline.py`: a missing `use_neg` means no negative conditions. Both baselines then
ran in a local test. The baseline plans and .bat files now also use the final setup (`long_<task>_5x5_anywhere`, 450 steps per goal),
so the old `long_<task>_5x5` folders on the workstation (blocks on the table only) aren't reused.

## Final runs (5 × 5 conditions, blocks anywhere, 450 steps per goal)

Five .bat files, each with its own new results folder (the old `results\long_runs_*` and `results\baseline_*` on the workstations
aren't reused):

| Run | .bat | What | Results |
|---|---|---|---|
| Chains 1 | `run_long_runs_1.bat` | button → drawer → switch, switch → button → drawer: 5 × 100 guided + 100 base each, 1350 steps | `results\final_chains_1` |
| Chains 2 | `run_long_runs_2.bat` | door → drawer: 5 × 100 guided + 100 base, 900 steps | `results\final_chains_2` |
| Single drawer | `run_long_runs_singles.bat` | drawer_open alone: 5 × 100 guided + 100 base, 450 steps | `results\final_singles` |
| Ablation 1 | `run_baseline_end_state.bat` | the three chains, only the last step's conditions (full end state), no switch, 5 × 100 | `results\final_ablation_end_state` |
| Ablation 2 | `run_baseline_all_conditions.bat` | the three chains, the conditions of every step at once, no switch, 5 × 100 | `results\final_ablation_all_conditions` |

- **Single goals, 5 × 100 each:** button_off, switch_on and door_right are the first goals of the chains (same scenes, conditions and
  guidance until the first switch), scored as done within 450 steps; drawer_open from its own run.
- **Three chains, not four:** button → grip is left out (grasping is beyond the paper and the base policy).
- Same seeds in the chains and the ablations, so they start from the same scenes.
- **Cut-offs:** a chain ends when its first goal isn't done after 800 steps; an ablation ends after 800 steps without any goal of the
  chain (`first_target_within`, copied from the chain by `make_chain_baselines.py`).
- **door → drawer stays in the ablations** (evaluated 2026-12-01): every reported chain gets both ablations, and it is the hard chain,
  where the late door switches cost most, so whether vanilla DynaGuide does better there is a real question. Cost: about 21 h per
  ablation.
- **Run times** (measured 167 s per 1000 guided env steps, 96 s without guidance): chains 1 roughly 40–50 h, chains 2 roughly 20 h,
  single drawer roughly 5 h, each ablation roughly 75–85 h (most rollouts run the full horizon; at most 63 h for the two button/switch
  chains and 21 h for door → drawer).

# Backup, irrelevant
## Homing test

**Question:** after the drawer, does guiding the arm towards spawn poses for some env steps help the next step (the button)?

In the spawn test, the button worked 49/60 from a spawn pose vs 39/60 from where the drawer step left the arm (p = 0.06).

**Setup:** fixed scene of drawer_button_door (drawer → button on), 3 × 60 rollouts, 600 steps, same seed. Home phase for 0, 40 or 80 env
steps after the switch. During it, the guidance pulls towards spawn-pose images and the switch isn't checked. `results/homing_test`.

| Home phase | Success | Drawer | Button after drawer | Median button time after the home phase |
|---|---|---|---|---|
| none | 44/60 | 57 | 44/57 = **77%** | 157 steps |
| 40 steps | 46/60 | 58 | 46/58 = **79%** | ~152 steps (192 incl. home) |
| 80 steps | 41/60 | 56 | 41/56 = **73%** | ~178 steps (258 incl. home) |

- **No effect:** 79% and 73% vs 77% (Fisher p = 0.82 and 0.67).
  - Paired by episode (same start), home40 vs none: 10 won, 8 lost. Home80 vs none: 10 won, 13 lost.
- **The arm leaves the drawer anyway:** median TCP distance to its spawn is 0.35 at the switch. 40 steps later it is 0.20 without the
  home phase and 0.17 with it, so the home phase adds little the policy doesn't do on its own.
- **Cost:** 80 home steps only cost time, and fewer buttons finish within 250 steps (19 vs 31).
- The drawer step and the switch are the same in all three (56–58 drawers, 0 too early, 0 missed).
- **Conclusion:** drop the home phase. The spawn-test gap (49 vs 39) doesn't come back as a gain when homing is added inside the chain.

## Door conditions test

**Question:** why does door_right fail after the button step of drawer_button_door (4/50 in the spawn test)? Is it the open drawer
itself, or that the conditions show the drawer in another state than the scene?

**Setup:** door_right alone, 50 scenes of the spawn test, arm at a spawn pose, 400 steps, scale 2, alpha 15, same seed. The drawer is
open or closed in the scene, times conditions rendered with the drawer open or closed (same robot poses). `results/door_conditions_test`.

| Scene \ conditions | Drawer open | Drawer closed |
|---|---|---|
| **Drawer open** | **8/50** (16%), door moved > 25%: 14 | 0/50, door moved: 2 |
| **Drawer closed** | 2/50, door moved: 3 | **9/50** (18%), door moved: 19 |

- **Matching conditions matter:** matched 17/100 vs mismatched 2/100 (Fisher p = 0.0004).
  - With mismatched conditions the arm mostly doesn't touch the door (45 and 46 of 50 don't move it).
  - Instead, it changes the drawer towards what the conditions show:
    - open scene, closed conditions: drawer_close 7×;
    - closed scene, open conditions: drawer_open 6×.
- **The drawer state itself doesn't matter:** 8/50 open vs 9/50 closed (p = 1.0).
- **Interpretation:** the guidance pulls towards the whole condition image. Any difference between the scene and the conditions is a
  target, not only the door. In drawer_button_door the drawer is open when the door step starts, so the conditions must show it open.
  make_task renders the conditions from the chain state, so they already do. Random-scene conditions make the guidance ignore such
  differences, since the other parts differ between the conditions.
- **The door stays weak:** even matched, 16–18% within 400 steps here, 36% alone in the long runs (800 steps, first step). About half
  the rollouts that start sliding the door finish it.

## Next

- **Chain baselines (vanilla DynaGuide, no goal switch)** for the three chains above 15%, same seeds and scenes as the long runs, 5 × 100,
  800 steps. Success = every behavior of the chain, in any order (`target_mode: all`). Guidance scale 1, alpha 30 for the whole rollout.
  Configs from `dynaguide_scripts/make_chain_baselines.py`.
  - `run_baseline_all_conditions.bat`: the conditions of every step at once → `results/baseline_all_conditions`
  - `run_baseline_end_state.bat`: only the last step's conditions, which show the full end state → `results/baseline_end_state`

- The door is the weakest goal. Possible levers: more steps, a stronger scale, more and closer door conditions.
- The grip: test guidance without the gripper dimension on grip_blue alone (see "Grip alone").
