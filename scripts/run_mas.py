"""Run the role-specialised multi-agent system (MAS) once. Same flags and wiring as run_agent.py.

python scripts/run_mas.py --target N27 --smoke
python scripts/run_mas.py --target N32 --pilot --target-model "GPT-3.5-Turbo (16K)" \
    --target-condition 3 --subset-percent 1
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_agent  # noqa: E402  (the SA entry point: one argument parser, one wiring)
from mas.arm import build_arm  # noqa: E402


def main(argv=None) -> dict:
    return run_agent.main(argv, arm=build_arm(ROOT))


if __name__ == "__main__":
    main()
