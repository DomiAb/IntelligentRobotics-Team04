@echo off
rem Long runs, single goals: drawer_open alone (grip_blue is left out, see Multigoal guidance results.md) in random scenes, the same steps as inside the long-run chains, to compare
rem each goal alone with the goal inside the chains. See calvin_exp_configs_examples\tasks\long_runs for the tasks and
rem calvin_exp_configs_examples\multigoal\plan_long_runs_singles.json for the plan.
rem Run it in the Anaconda Prompt with the dynaguide env active. It works from any folder:
rem     conda activate dynaguide
rem     DynaGuide-main\dynaguide_scripts\run_long_runs_singles.bat
rem
rem [1/3] the task, 5 poses rendered in 5 random scenes each (blocks anywhere), skipped when they are there
rem [2/3] 2 x 100 guided rollouts (seeds 0 and 1) and 100 of the base policy, up to 450 steps (one goal's budget), no video.
rem       Roughly 3 hours -> results\long_runs_singles
rem [3/3] the videos, rendered from the saved states with 8 workers, a frame every 4 steps, about 1 hour -> videos\ in each run folder
rem Ctrl+C stops, the same command continues where it stopped (the rollout task that was running starts again).

setlocal
cd /d "%~dp0.."

set AGENT=base_policy_300.pth
set GUIDANCE=dynamics_model_5900.pth
set CONDITIONS=datasets\guidance_conditions

if /i not "%CONDA_DEFAULT_ENV%"=="dynaguide" echo Note: the active conda env is "%CONDA_DEFAULT_ENV%", not dynaguide.
for %%F in (%AGENT% %GUIDANCE%) do if not exist "%%F" (
    echo Missing DynaGuide-main\%%F
    exit /b 1
)
if not exist "datasets\robot_poses\articulated\poses\switch_off.hdf5" (
    echo Missing DynaGuide-main\datasets\robot_poses. Copy it from the MacBook
    exit /b 1
)

echo.
echo [1/3] The tasks
for %%T in (drawer_open) do (
    if exist "%CONDITIONS%\long_%%T_5x5_anywhere\experiment.json" (
        echo     %%T is already there, skipped
    ) else (
        if exist "%CONDITIONS%\long_%%T_5x5_anywhere" rmdir /s /q "%CONDITIONS%\long_%%T_5x5_anywhere"
        python dynaguide_scripts\make_task.py --task calvin_exp_configs_examples\tasks\long_runs\%%T.json --output_folder %CONDITIONS%\long_%%T_5x5_anywhere || goto :failed
    )
)

echo.
echo [2/3] Rollouts
python dynaguide_scripts\run_experiments.py --plan calvin_exp_configs_examples\multigoal\plan_long_runs_singles.json ^
    --output_folder results\long_runs_singles --agent %AGENT% --guidance %GUIDANCE% || goto :failed

echo.
echo [3/3] Videos
python dynaguide_scripts\render_rollout_videos.py --results results\long_runs_singles --workers 8 || goto :failed

echo.
echo Done. Copy results\long_runs_singles to the MacBook.
exit /b 0

:failed
echo.
echo This step failed, see the message above. Start the same command again to continue.
exit /b 1
