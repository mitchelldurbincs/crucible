# Code Review Report — `crucible`

*Reviewed at commit `d7eb32c` (master). Verification: `pytest` → **176 passed, 1 skipped** (the skip is a Python 3.12-only `typing.get_protocol_members` cross-check; review ran on 3.11). `ruff check` → clean. `black --check` (defaults, the declared formatter) → all 26 files unchanged.*

---

## 1. Purpose and functionality

`crucible` is a **training-orchestration core for reinforcement-learning loops**, extracted from a sibling repository (Cartridge2, an AlphaZero project). It implements the classic synchronized AlphaZero iteration:

1. Clear the replay buffer (so each iteration trains only on data from the current model)
2. Run actor subprocesses for N self-play episodes
3. Train for M steps on the generated data
4. Evaluate the new model — a "gatekeeper" match against the current best model, an optional random-baseline match, and optional perfect-solver move scoring (connect4)
5. Promote the candidate to `best.onnx` if it clears the promotion rule; persist stats; repeat

The library's defining design decision is that it ships **zero hard runtime dependencies and zero backends**. Storage (replay buffer), training, self-play policies, evaluation, game configs, solver hooks, and tracing are all injected by the host through five required keyword-only factories on `Orchestrator.__init__`, with contracts expressed as 13 `@runtime_checkable` `typing.Protocol` interfaces in `src/crucible/protocols.py`. Weights & Biases logging is an optional extra (`pip install -e ".[wandb]"`) behind a fail-soft wrapper. The stated status is "complete for consumer #1 (Cartridge2's AlphaZero loop)" with a second consumer (a PPO loop) planned.

Supporting features: auto-resume from persisted `loop_stats.json`/`eval_stats.json`, graceful SIGINT/SIGTERM shutdown at phase boundaries (opt-out for hosts that own signals), MCTS simulation-count ramping across iterations, W&B metric forwarding via a per-step `metrics_hook`, and JSON stats files consumed by a web frontend.

## 2. Repository structure

```
crucible/
├── pyproject.toml            # setuptools, zero deps, [wandb] extra, pytest + ruff config
├── README.md                 # seam surface, wiring examples, logging notes, Gate B checklist
├── LICENSE                   # MIT
├── src/crucible/
│   ├── __init__.py
│   ├── protocols.py          # 13 runtime-checkable Protocols — the seam surface (authoritative)
│   ├── wandb_logger.py       # fail-soft W&B wrapper (null logger on any failure unless required=true)
│   ├── atomic_io.py          # atomic write/copy utilities (shipped for hosts; loop does not call them)
│   ├── backoff.py            # wait-with-exponential-backoff utility (also host-facing only)
│   ├── py.typed              # PEP 561 marker
│   └── orchestrator/
│       ├── __init__.py       # curated public re-exports with __all__
│       ├── orchestrator.py   # Orchestrator (the loop) + TrainSpec + train-metrics contract
│       ├── config.py         # LoopConfig, IterationStats dataclasses; derived paths
│       ├── actor_runner.py   # subprocess spawning, episode splitting, output relay, shutdown
│       ├── eval_runner.py    # EvalRunner: gatekeeper/baseline/solver evaluation
│       ├── promotion.py      # should_promote() pure function + PromotionMixin (best-model bookkeeping)
│       ├── eval_reporting.py # EvalReportingMixin: eval-record schema, solver history, W&B mirroring
│       └── stats_manager.py  # loop_stats/eval_stats/stats.json persistence + auto-resume load
└── tests/                    # 1:1 test module per source module, plus conftest.py
    ├── conftest.py           # forces WANDB_MODE=disabled for the suite
    ├── test_protocols.py     # PROTOCOL_MEMBERS registry pinning every Protocol's exact member set
    ├── test_orchestrator.py  # seam wiring, W&B lifecycle, auto-resume, shutdown, iteration flow
    ├── test_eval_runner.py   # solver metrics, promotion paths, record schema, seam call shapes
    ├── test_actor_runner.py  # real subprocess runs against a cross-platform fake actor
    └── ...                   # promotion, eval_reporting, stats_manager, wandb_logger, atomic_io,
                              # backoff, loop_config
```

Sizing: ~1,540 lines of source, ~2,540 lines of tests — a healthy ≈1.6:1 test-to-source ratio. The layout is the standard `src/` layout; tests mirror source modules one-to-one, which makes coverage gaps easy to spot (there are none at module granularity).

## 3. Architecture notes

- **Dependency injection over imports.** `Orchestrator` takes `replay_buffer_factory`, `trainer_factory`, `actor_runner_factory`, `eval_runner_factory`, and `trace_starter` as *required* keyword-only arguments — deliberately no defaults, so a missing backend fails at construction rather than degrading silently. `EvalRunner` is a second injection layer (`policy_loader`, `baseline_policy_factory`, `run_eval`, `game_config_getter`, `solver`).
- **Protocols as the contract, tests as the pin.** Each Protocol docstring states its *derivation* (exactly which members the moved code touches, and what the reference implementation is). `tests/test_protocols.py` holds a `PROTOCOL_MEMBERS` registry and parametrized tests proving each member list is both complete and minimal, plus a test that every exported Protocol is registered. Seam *call shapes* (exact keyword sets, argument identity, call ordering) are separately pinned by `TestSeamWiring` classes. This is an unusually rigorous way to keep an extracted library honest with its host.
- **Mixin composition for `EvalRunner`.** `PromotionMixin` (promotion decision + best-model files) and `EvalReportingMixin` (record schema + W&B) are mixed into `EvalRunner` and rely on attributes the host class defines (`self.config`, `self.best_solver_rate`, `self._solver_enabled`, …).
- **Fail-soft periphery, fail-loud core.** Metrics (W&B), solver scoring, and stats-file reading degrade with warnings and never crash training; missing backends and missing binaries raise immediately.
- **`TrainSpec` as a frozen boundary.** The 14-field subset of the host's 32-field trainer config that the loop controls; field defaults are the single source for the two loop-owned constants, and the README documents the intended three-place cost of extending it.

## 4. Coding conventions

The codebase is highly consistent. Observed conventions:

- **Python ≥ 3.10**, PEP 604 unions (`float | None`) in annotations throughout; `pathlib.Path` for all paths; `@dataclass` for config/stats; `NamedTuple` for the internal `_ActorProcess` record.
- **Typing:** full annotations on public surfaces; `py.typed` shipped. Structural typing via `Protocol` rather than ABCs. Runtime `isinstance` checks are documented as presence-only; signatures are a static contract.
- **Naming:** modules and functions `snake_case`; a single leading underscore for internal helpers and mixin-internal methods; module-level constants `UPPER_SNAKE` (`EVAL_TEMPERATURE`, `EXPECTED_TRAIN_METRIC_KEYS`); `*Like` suffix for structural Protocols.
- **Logging:** `logger = logging.getLogger(__name__)` per module; everything goes through `logging` (no `print`), including relayed subprocess output on a dedicated child logger (`…actor_runner.output`) so hosts can route or silence it. Log strings are eager f-strings rather than lazy `%`-style args — consistent, though it forfeits deferred formatting.
- **Docstrings and comments:** every module, class, and public method has a docstring; Google-style `Args:`/`Returns:`/`Raises:` sections. Comments overwhelmingly explain *why* (extraction provenance, contract rationale, ordering constraints) rather than *what* — e.g. the note that the W&B logger is created *after* auto-resume so the run name carries the true start iteration.
- **Public API curation:** `__all__` in `protocols.py`, `orchestrator.py`, and `orchestrator/__init__.py`, explicitly to keep the host's `import *` shim clean.
- **Error-handling style:** `logger.exception(...)` (with traceback) for phase failures that convert to `(False, elapsed)` returns; narrow exception tuples where the contract is specific (`(ImportError, RuntimeError)` for solver fail-soft; `(FileNotFoundError, CalledProcessError, OSError)` for git probing); broad `except Exception` only at documented fail-soft boundaries.
- **Tests:** pytest, class-grouped by concern (`TestSeamWiring`, `TestEvalFailurePaths`, …); descriptive sentence-style test names; hand-written fakes over `unittest.mock` (recording fakes like `FakeReplayBuffer`, `RecordingSolverHooks`); factory helpers (`make_orchestrator`, `make_runner`) with per-test overrides; deterministic fake clock for time-based tests; `tmp_path` everywhere; `conftest.py` hard-disables W&B. Cross-platform care is explicit (the fake actor is a Python stub behind a per-OS launcher; git tests pin `GIT_CEILING_DIRECTORIES`).
- **Tooling:** ruff (`E,F,I,W`, line 100) + black on defaults, deliberately mirroring the host repo's gates (documented in `pyproject.toml`). Both pass. `.gitattributes` normalizes line endings (`*.py text eol=lf`).

Minor inconsistencies (cosmetic): `wandb_logger.py` alone uses `from __future__ import annotations` and `collections.abc` imports, while the other modules use `typing.Callable`; `IterationStats.timestamp` is a naive (timezone-less) ISO timestamp.

## 5. Code quality — strengths

- **Excellent seam discipline.** The Protocol registry + member-pinning tests + keyword-set wiring tests mean an accidental seam change fails the suite in three independent ways. For an extraction library whose whole value is interface stability, this is the right investment.
- **Strong failure-path coverage.** Tests exercise the unhappy paths that usually go untested: corrupt JSON, missing models, exploding trainers/actors/eval functions, wandb init/log/finish failures, solver import failures, off-main-thread construction, shutdown mid-run.
- **Real subprocess tests, cross-platform.** `ActorRunner` is tested through actual `Popen` runs of a fake actor, verifying argv construction, env handoff (`CARTRIDGE_TRACE_ID`), episode splitting, output relay, failure propagation, and shutdown termination — on both POSIX and Windows.
- **Honest documentation.** The README's "Gate B" checklist explicitly enumerates what local testing could *not* prove (real Rust actor CLI, live PostgreSQL, real training data). Self-aware risk disclosure of this kind is rare and valuable.
- **Fast suite.** 176 tests in ~1.2 s keeps the feedback loop tight.
- **Graceful-shutdown design is coherent end to end:** signal handlers (or `request_shutdown()`), a live `shutdown_check` closure threaded into both the actor runner and `TrainSpec`, phase-boundary checks in `run_iteration`, and W&B closed in a `finally`.

## 6. Code smells

Ordered roughly by weight; none are severe, and several are consciously accepted trade-offs documented in-repo.

1. **Host-specific residue in a "host-agnostic" core.** The library aspires to generality, but Cartridge2 leaks through: `CARTRIDGE_TRACE_ID`/`CARTRIDGE_TRACE_PARENT` env-var names in `actor_runner.py:204-205`; `DEFAULT_PROJECT = "cartridge2"` in `wandb_logger.py:27`; the hard-coded `env_id == "connect4"` solver gate in `eval_runner.py:93`; the fully Cartridge2-shaped actor CLI in `_build_command` (`actor_runner.py:114-141`) and the error hint `"cd actor && cargo build --release"` (`actor_runner.py:111`); `"tictactoe"` as the default `env_id`. For consumer #2 these will either be dead weight or require renames that break consumer #1.
2. **Mixins with implicit attribute contracts.** `PromotionMixin` and `EvalReportingMixin` read `self.config`, `self.best_solver_rate`, `self._solver_disabled`, `self.wandb_logger`, etc., which only exist on the host class. The dependency is documented in docstrings and exercised in tests, but nothing (Protocol, ABC, or annotations on the mixins) enforces it — a type checker will flag every such access, which sits awkwardly next to the shipped `py.typed` marker. Relatedly, there is **no type-checking gate** in the repo (no mypy/pyright config), so the "full signatures are enforced statically" claim in `protocols.py` depends entirely on the host's tooling.
3. **Constructor does heavy lifting.** `Orchestrator.__init__` builds the replay buffer (a live DB connection in the reference host), installs process-wide signal handlers, performs disk I/O for auto-resume, and initializes a W&B run. Ordering is deliberate and tested, but constructors with network/disk/global side effects are hard to compose, and the signal handlers are never restored afterwards.
4. **Output-parameter style in `EvalRunner.run(iteration, eval_history)`.** The method both mutates the passed-in history list and returns rates; the orchestrator then persists the list it handed in. It works and is pinned by tests, but the split ownership of `eval_history` between `Orchestrator` and `EvalRunner` is easy to misuse.
5. **Mutation of caller-owned config.** `_auto_resume_if_needed` writes `self.config.start_iteration` on the `LoopConfig` the host passed in — surprising aliasing if the host reuses the config object.
6. **`stats.json` read-modify-write.** `StatsManager.update_stats_with_eval` merges into a file also written by the host trainer. It is atomic on write but not locked across processes; concurrent trainer writes can be lost (last-writer-wins). Likely fine in the synchronized loop, but it's an implicit single-writer assumption.
7. **Polling loops.** `ActorRunner.run` polls `poll()` every 100 ms rather than waiting on the processes; acceptable for responsiveness to `shutdown_check`, but it burns a little CPU and the 0.1 s constant is unnamed. Output-relay threads are joined with a 1 s timeout and are daemons — trailing output lines can in principle be dropped.
8. **No validation of `LoopConfig` invariants.** Nothing rejects `num_actors=0` (a `ZeroDivisionError` later in `actor_runner.py:173`), negative `iterations`, or a nonsensical `eval_win_threshold`. A `__post_init__` check would fail fast at the right place. Also `LoopConfig.log_level` is never consumed anywhere in this library, and the spawned actor's `--log-level` is hard-coded to `"info"` rather than derived from it.
9. **`_ActiveLogger` ignores its `run` handle** (`wandb_logger.py:47-67`): it stores `self._run` but logs via the global `wandb.log`, so it depends on global interpreter state that `reinit="finish_previous"` shuffles. Calling `self._run.log(...)` would be self-contained.

## 7. Potential issues

Concrete defects or risks, most significant first:

1. **Resume-critical stats files are written non-atomically.** `save_loop_stats` and `save_eval_stats` (`stats_manager.py:54-60`) write with a plain `open(path, "w")`. A crash or disk-full mid-write leaves truncated JSON in exactly the files auto-resume depends on. The failure is *handled* (corrupt files log a warning and start fresh — tested), but the consequence is silently restarting from iteration 1 and losing history. The repo already ships `atomic_io.atomic_write` a directory away; using it here would close the gap. The same applies to `best_model.json` writes in `promotion.py:105-106` and `promotion.py:184-185`.
2. **`best.onnx` promotion is not atomic.** `promote_to_best` uses `shutil.copy` (`promotion.py:130`), so a crash mid-copy leaves a corrupt best model that every later gatekeeper evaluation loads; any external reader (e.g. a frontend or a concurrently running eval) can also observe a partial file. `atomic_io.atomic_copy` exists and is unused here.
3. **No escalation from `terminate()` to `kill()` on shutdown.** In the shutdown path (`actor_runner.py:233-238`), `process.wait(timeout=5)` raises `TimeoutExpired` if an actor ignores SIGTERM; that propagates to the generic handler, which again only calls `terminate()` with `wait(timeout=2)` and swallows failures. A hung actor therefore survives "graceful shutdown" as an orphan while the loop reports failure and moves on.
4. **A persistently failing phase spins through all remaining iterations.** When the actor or trainer fails, `run_iteration` returns `None` and `run()` simply proceeds to the next iteration (`orchestrator.py:574-577`). With a systematically broken backend (missing binary is caught earlier, but e.g. a crashing trainer), a 100-iteration run performs 100 failed iterations — each clearing the replay buffer and re-spawning actors — with no failure budget, backoff, or abort.
5. **Misleading completion log.** `_log_completion_summary` prints `"Final evaluation: … win rate vs random"` (`orchestrator.py:554-556`), but `IterationStats.eval_win_rate` holds the **vs-best** win rate (it is the first element returned by `EvalRunner.run`). Log-only, but it mislabels the headline number of a training session.
6. **Off-by-one(ish) in the startup summary's ramp math.** `iters_to_max = max(1, (max_sims - start_sims) // ramp_rate)` (`orchestrator.py:482-484`) underestimates when max is reached: for the defaults (50→400, +20/iter) it logs "reaches max at iter 17", while `get_num_simulations` first hits the 400 cap at iteration 19 (`50 + (i-1)*20 ≥ 400 → i ≥ 18.5`). Log-only.
7. **Replay-buffer `close()` is not in a `finally`.** `run()` closes the W&B logger in a `finally` but calls `self._replay_buffer.close()` on the normal path only (`orchestrator.py:585`). An exception escaping the loop body (e.g. an `OSError` from `save_loop_stats`) or from `_log_completion_summary` leaks the buffer connection.
8. **First-promotion win rate is recorded as 100%.** The very first evaluation promotes unconditionally and writes `win_rate_when_promoted: 1.0` (`eval_runner.py:157-166`) — deliberate and tested, but it fabricates a statistic; `null` or a dedicated `"first"` marker would be more truthful for anything downstream that reads the file.
9. **No CI in this repository.** There are no workflow files; the suite and lint gates only run inside the host repo's CI (per the README's publishing plan). Until the "Gate B" wiring lands, a regression here is only caught by whoever remembers to run `pytest` locally. Relatedly, the README's own checklist confirms the highest-risk surfaces (real actor CLI compatibility, live PostgreSQL flow, real training data) remain unverified by any automated test.
10. **`_stream_output` can block on a final unterminated line** in edge cases (`readline()` blocks until the pipe closes; if a child forks and keeps the pipe open after exit, the daemon thread hangs past its 1 s join and the line is lost). Low probability with the real actor, worth knowing about.

## 8. Overall assessment

This is a small, disciplined, well-above-average codebase. The architecture (protocol-defined seams, required factories, fail-soft periphery) fits its purpose as an extracted core precisely, and the test suite is the standout: it pins interface *shape*, not just behavior, and covers failure paths most projects skip. The documentation is unusually candid about what is and isn't proven.

The main improvement themes are (a) **finish the atomicity story** — the repo ships the atomic-IO tools; the stats/promotion writes should use them; (b) **harden process shutdown** with a `kill()` escalation and a failure budget for repeated phase failures; (c) **decide how general the core really is** — either scrub the Cartridge2-specific constants behind seams before consumer #2 arrives, or document them as intentional; and (d) **stand up CI and a type-checking gate** so the `py.typed` promise and the "static enforcement" claims are backed by automation.

---

## Remediation (2026-07-10)

Themes (a), (b), and (d) were implemented on this branch after the review; theme (c) was deliberately deferred.

- **Potential issues #1 and #2 (non-atomic writes)** — all loop-owned persistence now goes through `atomic_io`: `loop_stats.json`, `eval_stats.json`, `stats.json` (replacing its hand-rolled fixed-name temp), `best_model.json`, and the `best.onnx` promotion copy. `atomic_write` was hardened into a drop-in for `open(path, "w")`: umask-default permissions instead of `mkstemp`'s 0600, a `.tmp` temp suffix that stays out of `*.json` globs, and a callback type (`Callable[[str], object]`) that accepts value-returning lambdas.
- **Potential issue #3 (no kill escalation)** — `ActorRunner._terminate_all` now terminates all actors in parallel and escalates to `kill()` (with a reaping wait) for any that ignore SIGTERM, from both the shutdown path and exception cleanup.
- **Potential issue #4 (failure spin-through)** — new `LoopConfig.max_consecutive_failures` (default 3; 0 restores the old behavior) aborts `run()` on systematic failure; shutdown-triggered aborts are not counted.
- **Potential issue #7 (buffer close not in `finally`)** — the replay buffer now closes in `run()`'s `finally` (an iteration that *raised* previously leaked it entirely), and the SIGINT/SIGTERM handlers captured at construction are restored there as well — the surgical portion of code smell #3; the constructor redesign itself stays deferred until consumer #2 forces an API revision.
- **Potential issue #9 and the type-gate half of smell #2** — `.github/workflows/ci.yml` now runs ruff, black, mypy, and pytest on {ubuntu, windows} × {3.10, 3.13}; a near-strict mypy configuration (strict minus `disallow_any_generics`) gates `src/crucible`, and the mixins' host contracts are explicit checked annotations (bare attribute annotations plus `NotImplementedError` method stubs) instead of docstring-only conventions.

Still open: Cartridge2-specific residue (smell #1), the log-only bugs (#5, #6), the first-promotion 100% win-rate stat (#8), and the `_stream_output` edge case (#10).
