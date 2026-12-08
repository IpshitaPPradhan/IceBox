"""Skip the U-Net tests in an environment without PyTorch (the Stage 1 environment)."""

import importlib.util

collect_ignore = [] if importlib.util.find_spec("torch") else ["test_unet.py"]
