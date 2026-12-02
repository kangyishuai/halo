"""Run Halo's environment evaluation with the registered ``tool_tables`` environment.

Run it from the repository root on the Halo image after serving a model with tool calling. The wrapper only
imports the registration; ``eval_env`` owns the endpoint, dataset and sampling flags.
"""

from __future__ import annotations

import tool_tables.halo_env  # noqa: F401  (registers tool_tables)
from scripts.environments.inference.eval_env import main

if __name__ == "__main__":
    main()
