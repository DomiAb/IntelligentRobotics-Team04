@echo off
rem Chain baseline: vanilla DynaGuide with the conditions of every step at once, no goal switch, for the three long-run chains
rem button_drawer_switch, switch_button_drawer and door_drawer (button_grip is left out, 2.4% even with the switch).
rem See calvin_exp_configs_examples\multigoal\plan_baseline_all_conditions.json for the plan and dynaguide_scripts\make_chain_baselines.py for the configs.
rem The other baseline runs on another workstation with the other run_baseline_*.bat.
rem Run it in the Anaconda Prompt with the dynaguide env active. It works from any folder:
rem     conda activate dynaguide
rem     DynaGuide-main\dynaguide_scripts\run_baseline_all_conditions.bat
rem
rem [1/4] the three chain tasks, 5 poses rendered in 5 random scenes each (blocks anywhere), skipped when they are there (same as the long runs)
rem [2/4] the baseline configs next to each chain's experiment.json
rem [3/4] per chain 5 x 100 rollouts with the seeds of the long runs, up to 450 steps per goal (1350 / 900), cut off after 800 steps
rem       without any goal of the chain, no video.
rem       Roughly 75 to 85 hours (most rollouts likely run the full horizon) -> results\final_ablation_all_conditions
rem [4/4] the videos, rendered from the saved states with 8 workers, a frame every 4 steps -> videos\ in each run folder
rem Ctrl+C stops, the same command continues where it stopped (the rollout task that was running starts again).

setlocal
cd /d "%~dp0.."

set AGENT=base_policy_300.pth
set GUIDANCE=dynamics_model_5900.pth
set CONDITIONS=datasets\guidance_conditions
set OUTPUT=results\final_ablation_all_conditions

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
echo [1/4] The tasks
for %%T in (button_drawer_switch switch_button_drawer door_drawer) do (
    if exist "%CONDITIONS%\long_%%T_5x5_anywhere\experiment.json" (
        echo     %%T is already there, skipped
    ) else (
        if exist "%CONDITIONS%\long_%%T_5x5_anywhere" rmdir /s /q "%CONDITIONS%\long_%%T_5x5_anywhere"
        python dynaguide_scripts\make_task.py --task calvin_exp_configs_examples\tasks\long_runs\%%T.json --output_folder %CONDITIONS%\long_%%T_5x5_anywhere || goto :failed
    )
)

echo.
echo [2/4] The baseline configs
python dynaguide_scripts\make_chain_baselines.py --chain %CONDITIONS%\long_button_drawer_switch_5x5_anywhere\experiment.json ^
    %CONDITIONS%\long_switch_button_drawer_5x5_anywhere\experiment.json %CONDITIONS%\long_door_drawer_5x5_anywhere\experiment.json || goto :failed

echo.
echo [3/4] Rollouts
python dynaguide_scripts\run_experiments.py --plan calvin_exp_configs_examples\multigoal\plan_baseline_all_conditions.json ^
    --output_folder %OUTPUT% --agent %AGENT% --guidance %GUIDANCE% || goto :failed

echo.
echo [4/4] Videos
python dynaguide_scripts\render_rollout_videos.py --results %OUTPUT% --workers 8 || goto :failed

echo.
echo Done. Copy %OUTPUT% to the MacBook.
exit /b 0

:failed
echo.
echo This step failed, see the message above. Start the same command again to continue.
exit /b 1
