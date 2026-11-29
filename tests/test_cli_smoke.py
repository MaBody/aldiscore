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


def test_library_warnings_reach_stderr_without_logging_setup(tmp_path):
    # Without any logging configuration, Python's last-resort handler
    # writes warnings to stderr. Nothing may end up on stdout.
    script = (
        "from aldiscore.prediction.extractor import FeatureExtractor\n"
        "from Bio.SeqRecord import SeqRecord\n"
        "from Bio.Seq import Seq\n"
        "records = [SeqRecord(Seq('ACGTACGT'), id=f's{i}') for i in range(2)]\n"
        "FeatureExtractor(records, data_type='DNA', validate='warn')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, check=False, text=True
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert "Need at least 3 sequences, found 2" in result.stderr
