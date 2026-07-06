# training-core

**Status: under construction** — modules are being extracted from Cartridge2 task-by-task.

Training-orchestration core extracted from the Cartridge2 sibling repo. The
orchestration loop lives here with zero hard runtime dependencies: generation,
training, and evaluation backends are injected through the `typing.Protocol`
interfaces in `training_core.protocols`.

Consumers: Cartridge2's AlphaZero loop (today); GeneralsRL's PPO loop (planned).

Optional extras: `pip install training-core[wandb]` for W&B logging support.
