@echo off
rem Door -> drawer with the paper's start poses (initial_calvin_robot_states_midpoint.json, as in the authors' door_right.json)
rem instead of the right-side poses of the final chains. Everything else as the final door chain (run_long_runs_2.bat): the same
rem conditions, scale, alpha, door cut-off after 800 steps and the same seeds (400 to 404), so the same scenes; only the start pose
rem differs. See calvin_exp_configs_examples\tasks\long_runs\door_drawer_paper_start.json and
rem calvin_exp_configs_examples\multigoal\plan_door_drawer_paper_start.json.
rem
rem Run it in the Anaconda Prompt with the dynaguide env active. It works from any folder:
rem     conda activate dynaguide
rem     DynaGuide-main\dynaguide_scripts\run_door_drawer_paper_start.bat
rem
rem [1/2] the task, 5 poses rendered in 5 random scenes each (blocks anywhere), under a minute, skipped when it is there
rem [2/2] 5 x 100 guided rollouts (seeds 0 to 4) and 100 of the base policy, up to 900 steps, no video -> results\final_chains_2_paper_start
rem       Estimate: 4 to 5 hours per guided seed (the door ablations on this setup), about 2 hours for the base policy, so about
rem       one day. Faster if the door succeeds more often (the episode ends when the chain is done).
rem Ctrl+C stops, the same command continues where it stopped (the rollout task that was running starts again).

setlocal
cd /d "%~dp0.."

set AGENT=base_policy_300.pth
set GUIDANCE=dynamics_model_5900.pth
set CONDITIONS=datasets\guidance_conditions
set TASK=door_drawer_paper_start

if /i not "%CONDA_DEFAULT_ENV%"=="dynaguide" echo Note: the active conda env is "%CONDA_DEFAULT_ENV%", not dynaguide.
for %%F in (%AGENT% %GUIDANCE%) do if not exist "%%F" (
    echo Missing DynaGuide-main\%%F
    exit /b 1
)
if not exist "datasets\robot_poses\articulated\poses\door_right.hdf5" (
    echo Missing DynaGuide-main\datasets\robot_poses. Copy it from the MacBook
    exit /b 1
)

echo.
echo [1/2] The task
if exist "%CONDITIONS%\long_%TASK%_5x5_anywhere\experiment.json" (
    echo     %TASK% is already there, skipped
) else (
    if exist "%CONDITIONS%\long_%TASK%_5x5_anywhere" rmdir /s /q "%CONDITIONS%\long_%TASK%_5x5_anywhere"
    python dynaguide_scripts\make_task.py --task calvin_exp_configs_examples\tasks\long_runs\%TASK%.json --output_folder %CONDITIONS%\long_%TASK%_5x5_anywhere || goto :failed
)

echo.
echo [2/2] Rollouts
python dynaguide_scripts\run_experiments.py --plan calvin_exp_configs_examples\multigoal\plan_%TASK%.json ^
    --output_folder results\final_chains_2_paper_start --agent %AGENT% --guidance %GUIDANCE% || goto :failed

echo.
echo Done. Copy results\final_chains_2_paper_start to the MacBook (into results\final).
exit /b 0

:failed
echo.
echo This step failed, see the message above. Start the same command again to continue.
exit /b 1
