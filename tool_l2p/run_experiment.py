"""File-path entrypoint for Accelerate launches.

`accelerate launch -m tool_l2p.experiment ...` is fragile in the shared
ToolHCL environment because module start-up can exit without surfacing useful
logs.  Keeping this tiny wrapper lets the launcher execute a normal script
path while preserving the same argparse entrypoint.
"""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from tool_l2p.experiment import main


if __name__ == "__main__":
    main()
