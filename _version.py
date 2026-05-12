"""Single source of truth for LoRA Data Prep version.

Both extract_clips.py (CLI) and lora_data_prep.py (GUI) import __version__
from here. Bumping version = edit this one line. Used for:

  - GUI window title bar
  - CLI argparse description
  - Anywhere else a version string is needed

Convention: bump on every shipped change per standing rule.
"""

__version__ = "0.0.7"
