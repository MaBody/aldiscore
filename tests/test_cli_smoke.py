"""
End-to-end checks of the real entry point in a fresh interpreter.

Everything else about the CLI is tested in-process in test_cli.py, which is
faster and counts towards coverage. These tests make sure the module still
runs as a program and that the score is the only thing on stdout.
"""

import subprocess
import sys


def _run(*args):
    return subprocess.run(
        [sys.executable, "-m", "aldiscore.main", *map(str, args)],
        capture_output=True,
        check=False,
        text=True,
    )


def test_predict_writes_only_the_score_to_stdout(demo_fasta):
    result = _run("predict", demo_fasta, "--in-type", "AA")
    assert result.returncode == 0, result.stderr
    assert 0.0 <= float(result.stdout) <= 1.0


def test_heuristic_writes_only_the_score_to_stdout(demo_dir):
    result = _run("heuristic", demo_dir)
    assert result.returncode == 0, result.stderr
    assert 0.0 <= float(result.stdout) <= 1.0


def test_closed_pipe_exits_without_traceback(demo_dir):
    # Like `aldiscore ... | head -1`: the reader stops after the first line.
    proc = subprocess.Popen(
        [sys.executable, "-m", "aldiscore.main", "heuristic", str(demo_dir)]
        + ["--method", "conf_entropy", "--out-format", "residue"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout.readline() == "sequence,position,score\n"
    proc.stdout.close()
    stderr = proc.stderr.read()
    proc.wait()
    assert "Traceback" not in stderr
