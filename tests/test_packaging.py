import importlib.metadata
import re
from pathlib import Path

import aldiscore
from aldiscore.main import main

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"


def test_package_data_present():
    assert (aldiscore.ROOT / "configs" / "config.yaml").is_file()
    assert (aldiscore.ROOT / "models" / "v1.0_aa.txt").is_file()
    assert (aldiscore.ROOT / "models" / "v1.0_dna.txt").is_file()


def test_version_matches_pyproject():
    # Fails when the installed metadata is stale; re-run `uv sync` or `pixi install`.
    match = re.search(r'^version\s*=\s*"([^"]+)"', PYPROJECT.read_text(), re.MULTILINE)
    assert match is not None
    assert importlib.metadata.version("aldiscore") == match.group(1)


def test_console_script_points_to_main():
    # Checks the installed metadata instead of PATH, so the test does not
    # depend on whether the virtual environment is activated.
    (entry_point,) = importlib.metadata.entry_points(
        group="console_scripts", name="aldiscore"
    )
    assert entry_point.load() is main
