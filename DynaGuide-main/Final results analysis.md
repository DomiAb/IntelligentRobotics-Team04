# Final runs: analysis and conclusions (draft for the final presentation)

Data as of 2026-12-03 23:45: 37 of 54 runs done, 3 still running (their episodes so far are included), 14 open. Setup, rules and the
runs are in `Multigoal guidance results.md` ("Final runs"). Tables and charts: `results/final_analysis/final_results.xlsx`, made by
`dynaguide_scripts/analyze_final_results.py` (rerun it when new results are in, see "Redrawing the charts").

**Still missing:** door → drawer, ours seeds 1–4 (seed 1 running, 2 rollouts) and both of its ablations (10 runs, all open);
switch → button → drawer, all-at-once seed 3 (99 of 100) and seed 4, end-state seed 4 (15 of 100).
Button → drawer → switch is complete for every method.

## Methods compared

Same start scenes (same seeds) and the same budget, 450 env steps per goal, for all of them:

| Name in the charts | What it is |
|---|---|
| Base policy (no guidance) | the diffusion policy alone |
| DynaGuide: end-state goal | DynaGuide as published, guided by images of the final state (the last step's conditions), no goal switch |
| DynaGuide: all goals at once | DynaGuide as published, guided by the images of every goal at once (the paper's way to give several goals) |
| Sequential DynaGuide (ours) | one goal's images at a time, the visual goal switch moves on when the goal is seen done |

**Headline rule (the real goal): every goal done in its turn, and all of them still done at the end of the episode.** Two
lenient rules are reported next to it: "in order" (an earlier goal may be undone later) and "any order" (every goal happened at
some point, the ablations' own rule).

**Our switch rule vs the paper's.** We count the switch as done at 80% of its way. Our visual goal switch moves on when the light
turns on, at about half the way, so it sometimes moves on before our rule counts the switch (12% of the switch steps). The paper
counts the switch when its light changes. "Paper switch rule" replays the same rollouts with the switch done when its light is on;
a lower bound, because an episode that ended under our rule can't continue in a replay. Only the switch rule changes.

## 1. Headline: sequential guidance makes chains work (safe to claim)

**Main rule: in order, all goals still done at the end.** Our switch rule → paper switch rule:

| Chain | Base policy | End-state goal | All goals at once | **Ours** |
|---|---|---|---|---|
| Button → Drawer → Switch | 2% → 2% | 0.4% → 0.4% | 18% → 19% | **74% → 77%** |
| Switch → Button → Drawer | 7% → 8% | 0% → 0% | 5% → 5% | **71% → 77%** |
| Door → Drawer (1 seed) | 0% | open | open | **21%** (no switch) |

**Lenient rules, ours vs the best baseline (all goals at once), our switch rule → paper switch rule:**

| Chain | In order (goals may be undone later) | Any order |
|---|---|---|
| Button → Drawer → Switch | ours 85% → 92%, all at once 26% → 30% | ours 89% → 95%, all at once 42% → 48% |
| Switch → Button → Drawer | ours 76% → 83%, all at once 5% → 6% | ours 79% → 86%, all at once 8% → 10% |

Base policy any order: 22% / 24%. All numbers per method and rule: sheet "1 Headline". n = 100 base, 500 per other method
(S→B→D ablations 415 / 399 so far, fewer under the main rule: running runs have no end state yet), door → drawer ours 100.

- **Under the strict, real goal ours still completes 71–74% of the chains (77% with the paper's switch rule); the best baseline
  18% and 5%.** p < 1e-33 vs every baseline on both three-goal chains (Fisher exact), p = 3e-7 vs the base policy on door → drawer.
- **About 15 points of our lenient 89% are undone goals** (the drawer closed again during the switch step, see section 6). The
  any-order 79–89% overstates the real goal; use the main rule on the slides.
- **The switch rule is our design, not a robot failure:** with the paper's rule ours gains 3–7 points, the baselines 0–1.
- **Holds per seed:** ours 69–79% and 66–76% per seed under the main rule, the best baseline seed 25%.
- **Same budget, faster:** ours reaches the final any-order rate of "all goals at once" (42%, after 1350 steps) at step ~380 on B→D→S.
- **Vanilla DynaGuide is worse than no guidance** on S→B→D (any order 8% vs 24%, p = 3e-5 for both variants) and with the end-state
  goal on B→D→S (2.4% vs 22%, p = 1e-10).

Slide message: *DynaGuide steers towards one goal. Given several goals, both natural ways to give them fail; given one at a time
with a switch, 71–74% of the chains end with every goal done in order (77% with the paper's switch rule).*

## 2. Why vanilla DynaGuide fails with several goals (the most interesting finding)

Share of episodes in which each goal happened (sheet "2 Goals"):

| Chain, goal | Shown done in the goal-image sets | Base | End-state goal | All at once | Ours |
|---|---|---|---|---|---|
| B→D→S button off | 3 of 3 | 49% | **3%** | 92% | 96% |
| B→D→S drawer open | 2 of 3 | 65% | 95% | 62% | 96% |
| B→D→S switch on | 1 of 3 | 52% | 94% | 60% | 89% |
| S→B→D switch on | 3 of 3 | 45% | 60% | 86% | 82% |
| S→B→D button off | 2 of 3 | 62% | **14%** | 44% | 90% |
| S→B→D drawer open | 1 of 3 | 70% | 97% | **19%** | 86% |
| B→D→S **all goals in one episode** | | 22% | 2% | 42% | **89%** |
| S→B→D **all goals in one episode** | | 24% | 8% | 8% | **79%** |

- **Single goals are not the difference, getting all of them in the same episode is.** Each baseline does some goals as often as
  ours (end-state: drawer and switch 94–97%; all at once: the first goal 86–92%), so the single-goal bars alone look similar. But
  every baseline drops at least one goal, and a chain needs all of them: the last group of bars (= the headline success) is where
  they fall to 2–42% and ours stays at 79–89%. In the chart this group sits last, and the title says it.

- **End-state goal: the small change gets lost.** The final-state images show button, drawer and switch done. DynaGuide reliably
  does the large visual changes (drawer, switch: 94–97%) but almost never the button, whose only trace is a small LED (3% and 14%,
  below the base policy's 49–62%). Once drawer and switch match the images, the remaining difference is too small to pull the arm.
- **All goals at once: the goal images contradict each other.** The image set of an early step shows the later goals *not* done
  yet. A goal shown done in fewer sets is pushed back: on S→B→D the drawer (shown open in 1 of 3 sets) opens in 19% of the
  episodes vs 70% without guidance. The goal shown done in every set is reached most often (92% and 86%).
  Not a strict law: on B→D→S the switch (1 of 3) still reaches 60%, about the base policy's 52%.
- **Ours** gives each goal its own images, so nothing contradicts: 82–96% for every goal.

Slide message: *one guidance target cannot express an order. Sequencing the targets fixes both failure modes.*

## 3. Chaining costs almost nothing (safe for button, switch, drawer)

Done within 450 steps of the start of the step, of the episodes that got to the step (sheet "3 Single vs chain"):

| Goal | Alone, ours | Alone, base | Inside a chain, ours |
|---|---|---|---|
| Button off | 85% | 26% | 77% after the switch |
| Switch on | 78% | 34% | 79% after button + drawer |
| Drawer open | 95% | 29% | 98% after the button, 96% after switch + button, **72% after the door** (n = 32) |
| Door right | 15% | 3% | (first goal) |

- The comparison that matters is guidance alone vs guidance inside a chain; the base policy is only the reference. The chart has
  one bar per row in three colors: gray = base policy, goal alone; light blue = guidance, goal alone; dark blue = guidance, goal
  inside a chain (after the goals before it).
- A goal inside a chain does about as well as alone. The handover (goal switch, arm starting where the last goal left it) costs
  little, except the button after the switch (−8 points) and the drawer after the door (−23 points, few rollouts so far).
- So chain success is set by the weakest single goal: the switch (78%) and above all the door (15% within 450 steps).

## 4. The goal switch is reliable

| Goal | Switched after the goal was done | Too early | Missed | Median delay |
|---|---|---|---|---|
| Button off | 98.4% | 1.6% | 0 | 11 steps |
| Switch on | 88.3% | **11.7%** | 0 | 15 steps |
| Drawer open | 99.4% | 0.6% | 0 | 12 steps |
| Door right | 91% | 3% | 6% | 13 steps |

- The only real weak spot is switch_on. It fires when the switch's light turns on, at about half the slider's way (0.044–0.053),
  before our success rule counts the switch (80% of the way). After that, the env still waits for the switch while the guidance
  has moved on to the button, and the chain fails. Goal switch errors end 13.4% of the S→B→D episodes, mostly this one (54 of the
  68 too-early switches; the other 14 are on the button).
- **With the paper's switch rule (the light changes), most of it disappears:** in order ≥ 83% on S→B→D (instead of 76%) and
  ≥ 92% on B→D→S (instead of 85%); under the main rule 77% and 77% (instead of 71% and 74%). The robot did turn the light on; the
  loss comes from our stricter rule. All numbers in section 1.

## 5. What limits the chains

Outcome of our episodes (sheet "4 Failures", share of all episodes):

| Chain | Success | First goal not reached in 800 steps | Out of time later | Goal switch error | Goal done before its turn |
|---|---|---|---|---|---|
| B→D→S | 85.4% | 4.0% | 8.0% | 0.4% | 2.2% |
| S→B→D | 76.0% | 7.6% | 3.0% | 13.4% | 0% |
| Door → Drawer | 24% | **67%** | 6% | 3% | 0% |

- **Single-goal competence, not chaining, is the limit.** Door → drawer fails at the door in two thirds of the episodes. Known
  reasons (results doc, "Door: paper setup vs long-run setup"): the right-side start poses, and the door is slow (median 455 steps).
- "Goal done before its turn": the switch got turned on by accident during an earlier step; since it was already on, its own step
  can't count it (in-order rule).

## 6. Caveats (say them on the slides or keep them ready)

- **Goals get undone.** An episode counts the moment its last goal is done, but the earlier ones aren't protected. On B→D→S the
  drawer was closed again during the switch step in 12% of the episodes: all goals still hold at the end in **75%** (vs 88.6%
  reached). S→B→D: 72% (the switch turned off again in 5%). Still far above the baselines (all at once: 22% and 6%; it often presses
  the button a second time, which turns the light back on). Sheet "9 End state", rule: at least half way, lights for switch/button.
- **The base policy has one seed** (100 rollouts per chain, 95% CI about ±8 points), the other methods five.
- **Rules differ by method only in favour of the baselines:** the base policy was run under the chain's cut-off (first goal within
  800 steps), so its any-order rate is a lower bound; the ablations only stop when no goal at all happened within 800 steps.
- **"All goals at once" is still climbing at 1350 steps** on B→D→S (37% → 42% over the last 150 steps). With more time it would get
  somewhat higher; at the same budget it reaches half of ours.
- **Door → drawer is preliminary** (1 seed, no ablations). Don't put it in the headline comparison until the runs are in.
- **Not comparable with the paper's 70%:** stricter success rules (drawer 75% of the way, switch 80%, door 87.5%) and a harder setup
  (random scenes, blocks anywhere). The single-goal drawer (95% within 450 steps, our stricter rule) looks at least as strong as
  the paper's (about 60%, from an appendix table not checked word for word).
- **Scope:** three chains of articulated goals (button, switch, drawer, door). Grasping fails already as a single goal (results doc,
  "Grip alone"), so these are not results on general long-horizon manipulation.
- **Side effects (backup only):** any guidance roughly halves the blocks pushed by accident (base 1.1 per 1000 steps, guided 0.35–0.6;
  sheet "8 Side effects"). Ours isn't better than vanilla DynaGuide there.

## 7. Where to put the focus

**Presentation:** the results part fits after slide 11 ("Why this is lightweight").
1. **Headline** (sheet 1): one chart, three chains × four methods. The core claim.
2. **Why vanilla fails** (sheet 2, the S→B→D panel is the clearest): this is what makes the talk more than "ours is higher". It
   shows *why* sequential goals are needed, with the paper's own method.
3. **Why ours works:** chaining is nearly free (sheet 3) and the switch is reliable (sheet 6, as a table).
4. **Limits, honestly:** first-goal competence (door, sheet 4), goals undone (sheet 9), the switch rule (section 4 above).
5. Backup: seeds (sheet 7), success over the episode (sheet 5), side effects (sheet 8).

**Remaining compute:**
1. Let door → drawer (ours, seeds 1–4) finish. Without it the door chain stays at 1 seed.
2. The door → drawer ablations (about 21 h each): nice to have, they don't change the message. If only one fits, run "all goals
   at once" (the stronger baseline) and leave out the end-state one.
3. No new experiments needed for the claims above. The switch-rule re-score (section 4) needs no new runs either.

**Wording to avoid:** "solves long-horizon tasks", "beats the paper", "robust to start poses". **Safe:** "on three chains of
articulated goals in CALVIN, sequential guidance with a visual goal switch ends 71–74% of the chains with every goal done in
order (77% with the paper's switch rule), where DynaGuide with all goals at once reaches 5–18% and the base policy 2–7%".

## Redrawing the charts

```
conda activate ml
cd DynaGuide-main
python dynaguide_scripts/analyze_final_results.py
```

- Reads everything in `results/final`: finished runs from their logs and rollout files, running runs from `console.txt`. New rollout
  files are replayed once (about 3 s each, plus ~25 s import), then cached in `results/final_analysis/cache`.
- Writes `results/final_analysis/final_results.xlsx`: one sheet per chart, the table it draws from at the top left, a README and a
  status sheet (which runs are in). The charts are native Excel charts: click to change colors, titles and labels, then copy into
  PowerPoint (Paste → Keep Source Formatting).
- **Colors, titles, labels, fonts, sizes, legend position, value labels and error bars** are set in `STYLE` at the top of the
  script, so they survive a rerun. Method colors are the same in every chart.
- **Keep a hand-styled workbook:** `--data-only` writes `final_results_data.xlsx` with the same sheets and cells but no charts; copy
  each table onto the same cells of the styled workbook and its charts follow.
