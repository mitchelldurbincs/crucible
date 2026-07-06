# training-core

**Status: complete for consumer #1 (Cartridge2's AlphaZero loop).** A second
consumer (GeneralsRL's PPO loop) is planned; see the preview below.

Training-orchestration core extracted from the Cartridge2 sibling repo. The
synchronized loop (clear buffer → generate → train → evaluate → promote)
lives here with **zero hard runtime dependencies**: generation, training,
and evaluation backends are injected through the `typing.Protocol`
interfaces in `training_core.protocols`.

## Install

```bash
pip install -e .           # library only, no runtime deps
pip install -e ".[wandb]"  # + Weights & Biases logging support
```

## Seam surface

`Orchestrator.__init__` takes every backend through five **required**
keyword-only factories (no defaults — a missing factory fails loudly at
construction):

| Factory | Contract (one line) |
| --- | --- |
| `replay_buffer_factory()` | Builds the shared transition store once; the loop calls `clear_transitions()`, `vacuum()`, `count(env_id=...)`, and `close()` on it (`ReplayBuffer`). |
| `trainer_factory(spec)` | Builds one iteration's trainer from a `TrainSpec`; only `train()` is called, and only `.total_loss` is read off its result (`TrainerLike`). |
| `actor_runner_factory(config, shutdown_check=...)` | Builds the self-play phase once; the loop calls `run(num_episodes, iteration, trace_id=...)` and unpacks `(success, elapsed_seconds)` (`ActorRunnerLike`). |
| `eval_runner_factory(config, wandb_logger=...)` | Builds the evaluation phase once (after auto-resume); the loop calls `run(iteration, eval_history)` → `(win_rate, draw_rate, elapsed)` and reads `.best_iteration` (`EvalRunnerLike`). |
| `trace_starter()` | Begins one iteration's tracing context in the host's logging system and returns the trace id, which is forwarded to the actor phase. |

The authoritative surface is `src/training_core/protocols.py` (13
runtime-checkable Protocols) together with the `PROTOCOL_MEMBERS` registry
in `tests/test_protocols.py`, which pins every Protocol's exact member set
— a seam change that isn't reflected there fails the suite.

The package also ships `atomic_io` and `backoff` as standalone utilities.
The orchestrator loop itself does **not** call them — they moved here
because Cartridge2's checkpoint/storage code consumes them; a consumer
wires them in only if it wants them.

## Wiring example (Cartridge2, the reference consumer)

Cartridge2's composition root is
`Cartridge2/trainer/src/trainer/orchestrator/orchestrator.py` — a thin
subclass that pre-binds the repo's concrete pieces so the pre-extraction
`Orchestrator(config)` signature survives:

```python
from training_core.orchestrator.orchestrator import Orchestrator as CoreOrchestrator


class Orchestrator(CoreOrchestrator):
    def __init__(self, config: LoopConfig):
        super().__init__(
            config,
            replay_buffer_factory=create_replay_buffer,  # PostgreSQL store
            trainer_factory=_make_trainer,        # TrainSpec -> TrainerConfig -> Trainer
            actor_runner_factory=ActorRunner,     # subclass injecting Rust-binary paths
            eval_runner_factory=EvalRunner,       # subclass injecting ONNX/random
                                                  #   policies, eval loop, solver hooks
            trace_starter=_start_iteration_trace, # structured-logging trace context
        )
```

`EvalRunner` itself is a second injection layer: the core class takes
`policy_loader`, `baseline_policy_factory`, `run_eval`,
`game_config_getter`, and optional `solver` hooks by constructor.

## Second-consumer preview (GeneralsRL PPO)

What a GeneralsRL composition root would provide — no subprocesses, no
PostgreSQL, no solver:

```python
Orchestrator(
    config,
    replay_buffer_factory=RolloutStore,       # in-process buffer implementing
                                              #   clear/vacuum/count/close
    trainer_factory=lambda spec: PPOTrainer(  # PPO consuming the TrainSpec-
        spec                                  #   equivalent fields (steps, lr,
    ),                                        #   device, hooks)
    actor_runner_factory=GymSelfPlayRunner,   # parallel Gym self-play instead of
                                              #   actor subprocesses: ActorRunnerLike
                                              #   only requires .run(...) -> (ok, secs)
    eval_runner_factory=lambda cfg, wandb_logger=None: EvalRunner(
        cfg, wandb_logger,
        policy_loader=load_checkpoint_policy,  # checkpoint path -> policy
        baseline_policy_factory=ScriptedBot,   # scripted-bot baseline
        run_eval=play_pool_matches,            # pool evaluation
        game_config_getter=generals_config,
        solver=None,                           # no perfect solver for Generals
    ),
    trace_starter=lambda: uuid4().hex,
)
```

## TrainSpec maintenance note

`TrainSpec` is the orchestrator-controlled **14-field subset** of
Cartridge2's 32-field `TrainerConfig` — exactly the keywords the loop
decides per iteration. Adding a loop-driven trainer field therefore touches
three places: the `TrainSpec` field, the consumer's conversion
(Cartridge2's `_make_trainer`), and the core call site in
`Orchestrator._run_trainer`. That is the intended cost of the boundary,
not a defect: fields the loop does *not* control (weight decay, grad
clipping, network arch, …) stay host-side and never pass through here.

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

## Gate B — run-elsewhere checklist

The extraction was verified on a Windows laptop that cannot run servers,
subprocesses, or PostgreSQL. Behavioral equivalence must be confirmed once
on a machine with Docker + PostgreSQL + a built Rust actor:

- [ ] **(a) Baseline run**: on Cartridge2 `main`, run ONE orchestrated
  TicTacToe iteration
  (`python -m trainer loop --iterations 1 --episodes 20 --steps 50
  --env-id tictactoe`; fix every exposed seed knob identically for both
  runs), and capture `data/stats.json` + `data/loop_stats.json`.
- [ ] **(b) Branch run**: same command, same seeds, on
  `feat/training-core-extraction` with training-core installed
  (`pip install -e <path-to-training-core>` before the trainer).
- [ ] **(c) Diff** the two `stats.json` / `loop_stats.json` pairs for
  behavioral equivalence (timing fields will differ; counts, losses, eval
  records, and promotion decisions must not).

**Delegated risks — what the local suites could NOT exercise** (all
subprocess-run tests are Windows-red, and the composition test runs
`episodes_per_iteration=0`, so zero actor processes ever spawn):

1. Actor command construction (`ActorRunner._build_command`) against the
   real Rust actor's CLI.
2. The trace-id → `CARTRIDGE_TRACE_ID` environment handoff into spawned
   actor processes.
3. Subprocess lifecycle: spawn, log streaming, shutdown, and failure
   propagation across real processes.
4. The real PostgreSQL transition flow (`clear_transitions` / `vacuum` /
   `count` against a live database; local runs used fakes, and Cartridge2's
   PG-dependent tests are among its 20 skips).
5. The trainer's data read: with `episodes=0` the stub trainer never reads
   real transitions, so TrainSpec-driven training on real data is unproven
   locally.

- [ ] **(d) Publishing steps (ready to apply — deliberately NOT committed;
  training-core is local-only until this is done)**:

  1. Create `github.com/mitchelldurbincs/training-core` (private or
     public — the MIT `LICENSE` is already in-repo), then from this
     directory:

     ```bash
     git remote add origin https://github.com/mitchelldurbincs/training-core.git
     git push -u origin master
     ```

  2. In ONE Cartridge2 commit, declare the dependency AND wire CI.

     `trainer/pyproject.toml` — append to the existing `dependencies`
     list (after `"wandb>=0.16",`):

     ```toml
         "training-core @ git+https://github.com/mitchelldurbincs/training-core",
     ```

     `.github/workflows/ci.yml` — in the `python-test` job, insert this
     step between `actions/setup-python@v5` and the existing
     `Install package with dev dependencies` step:

     ```yaml
           - name: Install training-core
             run: pip install "training-core @ git+https://github.com/mitchelldurbincs/training-core"
     ```

     Notes: with the pyproject line in place, CI's `pip install -e ".[dev]"`
     would also resolve training-core from GitHub on its own — the explicit
     step just makes failures obvious; a locally pre-installed editable
     training-core is left untouched (pip satisfies the requirement by
     name). If the GitHub repo is **private**, CI additionally needs a PAT
     (the default `GITHUB_TOKEN` cannot read other repos), e.g. a
     `git config url."https://x-access-token:${{ secrets.TRAINING_CORE_TOKEN }}@github.com/".insteadOf "https://github.com/"`
     step before both installs.
