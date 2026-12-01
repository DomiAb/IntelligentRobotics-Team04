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
  2026-11-30 the default is 5 poses in 5 random scenes = 25 per step; the long runs above used 3 × 4.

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
- The switch never switched too early on button, drawer or door. It missed 2 (button), 21 (drawer) and 30 (door) finished steps; the
  missed doors were often late, close to the horizon.
- On switch_on, it often switches at about 81% of the way, when the light turns on. That is why the rule was moved to 80%.

## Each goal alone vs inside the chains

The first step of every long-run chain is that goal alone in the long-run setup: same scenes, conditions, rules and horizon.

| Goal | Alone, guided | Alone, base policy | Inside the chains (of the rollouts that reached the step) | Chains |
|---|---|---|---|---|
| button off | **94%** (936/1000) | 51% (101/200) | after switch: 81% | 54.8%, 52.0%, 2.4% |
| switch on | **69%** (347/500) | 25% (25/100) | after button + drawer: 61% | 54.8%, 52.0% |
| door right | **36%** (179/500) | 5% (5/100) | – | 23.0% |
| drawer open | *running: `run_long_runs_singles.bat`* | | after button 96%, after switch + button 92%, after door 64% | 54.8%, 52.0%, 23.0% |
| grip blue | *running: `run_long_runs_singles.bat`* | | after button: 3% | 2.4% |

Without the long-run setup (not comparable, for reference only):
- drawer_open alone in random scenes, 400 steps, 20 rollouts: 17/20.
- door_right in the paper setup, 400 steps: 43%.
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
- **Grip:** fails already after the button (3%). In the rollouts the guidance pulls towards blocks, but often the wrong ones (red/pink
  displaced 613×, blue 121×). The single-goal run shows whether the grip fails on its own.

<br>

---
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

- `dynaguide_scripts/run_long_runs_singles.bat`: drawer_open and grip_blue alone in the long-run setup, 2 × 100 guided + 100 base, 800
  steps, about 12 hours → `results/long_runs_singles`. Fills the two open rows of the singles table.
- The door is the weakest goal. Possible levers: more steps, a stronger scale, more and closer door conditions.
- The grip: check whether it fails on its own (single run) before changing the chain.
