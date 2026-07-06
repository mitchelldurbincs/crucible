import os

# Keep tests from hitting the W&B cloud or blocking on credential prompts.
# Tests that exercise the active-logger path delete this var and inject a
# fake wandb module instead.
os.environ.setdefault("WANDB_MODE", "disabled")
