# crucible

**Status: complete for consumer #1 (Cartridge2's AlphaZero loop).** A second
consumer (GeneralsRL's PPO loop) is planned; see the preview below.

Training-orchestration core extracted from the Cartridge2 sibling repo. The
synchronized loop (clear buffer → generate → train → evaluate → promote)
lives here with **zero hard runtime dependencies**: generation, training,
and evaluation backends are injected through the `typing.Protocol`
interfaces in `crucible.protocols`.

## Install

```bash
pip install -e .           # library only, no runtime deps
pip install -e ".[wandb]"  # + Weights & Biases logging support
pip install -e ".[dev]"    # + pytest/ruff/black (what CI runs)
```

## Development

```bash
pip install -e ".[dev]"
pytest              # 180+ tests, ~1s, no network or database required
ruff check .
black --check .
```

CI (`.github/workflows/ci.yml`) runs the suite on Python 3.10-3.13 plus
Windows, and the lint/format gates once. The `PROTOCOL_MEMBERS` registry in
`tests/test_protocols.py` is what makes a seam change fail the suite, so a
green CI run is the check that this package's contract with its consumers
still holds.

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

The authoritative surface is `src/crucible/protocols.py` (13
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
from crucible.orchestrator.orchestrator import Orchestrator as CoreOrchestrator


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

## Logging note

crucible emits everything through the `logging` module — including relayed
actor-subprocess output and the W&B run URL, which used to go to raw
`stdout` via `print()`. Actor output lands on the dedicated child logger
`crucible.orchestrator.actor_runner.output` (line-prefixed with the actor
id) so hosts can route or silence it independently. Anything that scraped
stdout for `[actor-N] ...` lines or `[wandb] run_url=...` needs a logging
handler instead.

## TrainSpec maintenance note

`TrainSpec` is the orchestrator-controlled **14-field subset** of
Cartridge2's 32-field `TrainerConfig` — exactly the keywords the loop
decides per iteration. Adding a loop-driven trainer field therefore touches
three places: the `TrainSpec` field, the consumer's conversion
(Cartridge2's `_make_trainer`), and the core call site in
`Orchestrator._run_trainer`. That is the intended cost of the boundary,
not a defect: fields the loop does *not* control (weight decay, grad
clipping, network arch, …) stay host-side and never pass through here.

## Durability and failure behavior

Every file this package writes that outlives the process -- `loop_stats.json`,
`eval_stats.json`, `stats.json`, `best_model.json`, and the promoted
`best.onnx` -- goes through `crucible.atomic_io`, which writes to a temp file
in the destination's directory, fsyncs it, and renames. A crash mid-write
leaves the previous file intact rather than a truncated one.

Two failure behaviors are worth knowing before upgrading:

1. **A corrupt `loop_stats.json` stops the run.** That file is the sole
   source of truth for where a run resumes. A *missing* one still means
   "start fresh"; an *unreadable* one now raises
   `crucible.orchestrator.CorruptStateError` instead of silently resetting to
   iteration 1 and retraining from scratch. The damaged file is moved to
   `loop_stats.json.corrupt-<timestamp>` first, so the original path is free
   for a deliberate fresh start and the bytes survive for diagnosis.

2. **An unloadable model file is reported distinctly.** A `best.onnx` or
   `latest.onnx` that the injected `policy_loader` rejects raises
   `ModelLoadError` internally, which `EvalRunner.run` logs as its own
   condition rather than as a generic "Evaluation failed". Evaluation stays
   fail-soft -- the loop must not die over metrics -- but a broken gatekeeper
   no longer looks like an ordinary skipped eval.

Promotion is the last durable act of an evaluation: every match runs and the
eval record is built before `best.onnx` changes, so a failure partway leaves
the previous best model untouched with nothing recorded, rather than a
promoted model no record accounts for. One consequence for readers of
`eval_stats.json`: `vs_best_opponent_iteration` names the model actually
played against, where it previously named the candidate itself on any
iteration that promoted.

`ActorRunner` shutdown escalates SIGTERM to SIGKILL. Any actor that survives
both is listed in `ActorRunner.orphaned_actor_ids` and logged as an error --
a surviving actor keeps writing transitions into the shared replay buffer, so
a restarted run would train on a mix of fresh and stale-model data.

## Known issues

The suite is green on both POSIX and Windows. Outstanding items, none
blocking:

- `LoopConfig.iterations` means "iterations this session" in `Orchestrator.run`
  but "the whole run" in the `lr_total_steps` the trainer receives. On a
  resumed run `start_step` can reach or exceed `lr_total_steps`, exhausting
  the LR schedule. Fixing it changes training behavior on resume, so it is
  deliberately held for a coordinated change with the consumer plus a Gate B
  equivalence run.
- The W&B logger is the one backend that is not an injected seam, and
  `wandb_logger.DEFAULT_PROJECT` still names the reference consumer.
- Timestamps are naive local time, and `stats.json` records eval times as
  epoch floats re-stamped on every write rather than when the eval ran.

(Previously, the 5 `TestActorRunnerRun` cases in `tests/test_actor_runner.py`
that assert a successful run failed on Windows: the fake actor was a POSIX
shell script, which `subprocess.Popen` cannot execute there (`[WinError 193]`).
The fake actor's behavior now lives in a Python stub that the real
`ActorRunner.run()` path spawns through a tiny per-OS launcher — a `.cmd` shim
on Windows, a `#!/bin/sh` script on POSIX — so the subprocess coverage runs
identically on both platforms.)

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
  `feat/crucible-extraction` with crucible installed
  (`pip install -e <path-to-crucible>` before the trainer).
- [ ] **(c) Diff** the two `stats.json` / `loop_stats.json` pairs for
  behavioral equivalence (timing fields will differ; counts, losses, eval
  records, and promotion decisions must not).

**Delegated risks — what the local suites could NOT exercise** (the
subprocess-run tests now pass cross-platform, but they drive a *fake* Python
actor, not the real Rust binary; and the composition test runs
`episodes_per_iteration=0`, so no real actor process ever spawns):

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
  crucible is local-only until this is done)**:

  1. Create `github.com/mitchelldurbincs/crucible` (private or
     public — the MIT `LICENSE` is already in-repo), then from this
     directory:

     ```bash
     git remote add origin https://github.com/mitchelldurbincs/crucible.git
     git push -u origin master
     ```

  2. In ONE Cartridge2 commit, declare the dependency AND wire CI.

     `trainer/pyproject.toml` — append to the existing `dependencies`
     list (after `"wandb>=0.16",`):

     ```toml
         "crucible @ git+https://github.com/mitchelldurbincs/crucible",
     ```

     `.github/workflows/ci.yml` — in the `python-test` job, insert this
     step between `actions/setup-python@v5` and the existing
     `Install package with dev dependencies` step:

     ```yaml
           - name: Install crucible
             run: pip install "crucible @ git+https://github.com/mitchelldurbincs/crucible"
     ```

     Notes: with the pyproject line in place, CI's `pip install -e ".[dev]"`
     would also resolve crucible from GitHub on its own — the explicit
     step just makes failures obvious; a locally pre-installed editable
     crucible is left untouched (pip satisfies the requirement by
     name). If the GitHub repo is **private**, CI additionally needs a PAT
     (the default `GITHUB_TOKEN` cannot read other repos), e.g. a
     `git config url."https://x-access-token:${{ secrets.CRUCIBLE_TOKEN }}@github.com/".insteadOf "https://github.com/"`
     step before both installs.
