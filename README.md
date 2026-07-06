# training-core

**Status: under construction** — modules are being extracted from Cartridge2 task-by-task.

Training-orchestration core extracted from the Cartridge2 sibling repo. The
orchestration loop lives here with zero hard runtime dependencies: generation,
training, and evaluation backends are injected through the `typing.Protocol`
interfaces in `training_core.protocols`.

Consumers: Cartridge2's AlphaZero loop (today); GeneralsRL's PPO loop (planned).

Optional extras: `pip install training-core[wandb]` for W&B logging support.

## Known issues

On Windows, exactly 5 tests fail — the `TestActorRunnerRun` cases in
`tests/test_actor_runner.py` that assert a successful run
(`test_single_actor_success`, `test_episodes_split_with_remainder_to_first_actor`,
`test_zero_episode_actors_not_spawned`, `test_mcts_simulations_follow_ramp_schedule`,
`test_no_trace_id_leaves_env_unset`). The suite's fake actor binary is a POSIX
shell script, which `subprocess.Popen` cannot execute on Windows
(`[WinError 193]`), so `ActorRunner.run()` reports failure before those
assertions can hold; the class's 3 failure-path tests pass incidentally. The
tests moved as-is from Cartridge2, which showed the same 5 Windows-only reds,
and pass on POSIX.
