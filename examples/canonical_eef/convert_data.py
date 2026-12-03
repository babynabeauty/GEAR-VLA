"""Compatibility entry point for the original single-arm data layout."""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.custom_robot.convert_data import main as convert
from examples.custom_robot.convert_data import read_episode as read_episode


def main() -> None:
    convert(dataset_name="single_arm", default_output_dir=Path("data/my_robot_rlds"))


if __name__ == "__main__":
    main()
