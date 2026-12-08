@echo off
rem Final runs, single goals part 2: drawer_close, button_on and door_left alone, in the setup of final_singles (random scenes, blocks
rem anywhere, conditions 5 poses in 5 random scenes, right-side start poses, up to 450 steps). With final_singles (drawer_open) and the
rem first steps of the chains (button_off, switch_on, door_right) every task of the paper but switch_off gets a single-goal number.
rem See calvin_exp_configs_examples\tasks\long_runs for the tasks and calvin_exp_configs_examples\multigoal\plan_final_singles_2.json
rem for the plan: per goal 5 x 100 guided rollouts (seeds 0 to 4) and 100 of the base policy, no video.
rem
rem Run it in the Anaconda Prompt with the dynaguide env active. It works from any folder:
rem     conda activate dynaguide
rem     DynaGuide-main\dynaguide_scripts\run_final_singles_2.bat                       all three goals, about 22 hours
rem     DynaGuide-main\dynaguide_scripts\run_final_singles_2.bat door_left             only these goals (to split over two machines:
rem     DynaGuide-main\dynaguide_scripts\run_final_singles_2.bat drawer_close button_on    door_left ~12 h on one, the other two ~10 h)
rem
rem [1/2] all three tasks, 5 poses rendered in 5 random scenes each (blocks anywhere), under a minute each, skipped when there
rem [2/2] the rollouts -> results\final_singles_2. Estimates from final_singles on this workstation: drawer_close ~5 h,
rem       button_on ~5 h, door_left ~12 h (it fails often, so most rollouts run the full 450 steps)
rem Ctrl+C stops, the same command continues where it stopped (the rollout task that was running starts again).

setlocal enabledelayedexpansion
cd /d "%~dp0.."

set AGENT=base_policy_300.pth
set GUIDANCE=dynamics_model_5900.pth
set CONDITIONS=datasets\guidance_conditions
set PLAN=calvin_exp_configs_examples\multigoal\plan_final_singles_2.json
set GOALS=%*
if "%GOALS%"=="" set GOALS=drawer_close button_on door_left

if /i not "%CONDA_DEFAULT_ENV%"=="dynaguide" echo Note: the active conda env is "%CONDA_DEFAULT_ENV%", not dynaguide.
for %%F in (%AGENT% %GUIDANCE%) do if not exist "%%F" (
    echo Missing DynaGuide-main\%%F
    exit /b 1
)
if not exist "datasets\robot_poses\articulated\poses\door_left.hdf5" (
    echo Missing DynaGuide-main\datasets\robot_poses. Copy it from the MacBook
    exit /b 1
)

set EXPERIMENTS=
for %%T in (%GOALS%) do (
    if not exist "calvin_exp_configs_examples\tasks\long_runs\%%T.json" (
        echo Unknown goal %%T, use drawer_close, button_on or door_left
        exit /b 1
    )
    for %%S in (0 1 2 3 4) do set EXPERIMENTS=!EXPERIMENTS! %%T_seed%%S
)

echo.
echo [1/2] The tasks (all three, even when only some goals run: run_experiments reads every task of the plan)
for %%T in (drawer_close button_on door_left) do (
    if exist "%CONDITIONS%\long_%%T_5x5_anywhere\experiment.json" (
        echo     %%T is already there, skipped
    ) else (
        if exist "%CONDITIONS%\long_%%T_5x5_anywhere" rmdir /s /q "%CONDITIONS%\long_%%T_5x5_anywhere"
        python dynaguide_scripts\make_task.py --task calvin_exp_configs_examples\tasks\long_runs\%%T.json --output_folder %CONDITIONS%\long_%%T_5x5_anywhere || goto :failed
    )
)

echo.
echo [2/2] Rollouts:%EXPERIMENTS%
python dynaguide_scripts\run_experiments.py --plan %PLAN% --experiments%EXPERIMENTS% ^
    --output_folder results\final_singles_2 --agent %AGENT% --guidance %GUIDANCE% || goto :failed

echo.
echo Done. Copy results\final_singles_2 to the MacBook (into results\final).
exit /b 0

:failed
echo.
echo This step failed, see the message above. Start the same command again to continue.
exit /b 1
