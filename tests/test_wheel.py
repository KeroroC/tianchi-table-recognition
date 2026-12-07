"""Check the installed wheel from outside the source tree."""

import json
import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

from tianchi_table_recognition.config import load_config


def test_installed_wheel_loads_the_same_defaults_as_source(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    target = tmp_path / "installed"
    subprocess.run(
        [sys.executable, "-m", "hatchling", "build", "-t", "wheel", "-d", str(tmp_path)],
        cwd=repo,
        check=True,
    )
    (wheel,) = tmp_path.glob("*.whl")
    subprocess.run(
        [
            "uv", "pip", "install", "--offline", "--no-cache", "--no-deps",
            "--python", sys.executable, "--target", str(target), str(wheel),
        ],
        cwd=tmp_path,
        check=True,
    )
    probe = dedent("""\
        from pathlib import Path
        import tianchi_table_recognition.config as config

        assert Path(config.__file__).is_relative_to(Path("installed").resolve())
        print(config.load_config(env={}).model_dump_json())
    """)
    installed = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(target)},
        capture_output=True,
        text=True,
    )
    assert installed.returncode == 0, installed.stderr
    assert json.loads(installed.stdout) == load_config(env={}).model_dump(mode="json")
