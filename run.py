"""Run the plume survey experiment from a source checkout."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))

from info_theory.launcher import main


if __name__ == '__main__':
    main()
