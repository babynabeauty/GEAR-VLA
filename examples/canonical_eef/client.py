"""Compatibility entry point for the custom robot client."""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.custom_robot.client import main


if __name__ == "__main__":
    main()
