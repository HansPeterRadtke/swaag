from __future__ import annotations

import subprocess
import sys


def test_benchmark_runner_module_is_a_real_python_entrypoint():
    result = subprocess.run(
        [sys.executable, "-m", "swaag.benchmark.benchmark_runner", "--help"],
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0
    assert "completion-evaluation" in result.stdout
