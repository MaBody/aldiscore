"""
CLI contract: arguments, exit codes, and what goes to stdout and stderr.

Runs `main()` in-process. test_cli_smoke.py covers the real entry point.
"""

import csv
import io
import itertools
import logging
import sys
from typing import NamedTuple

import numpy as np
import pytest
from Bio import AlignIO, SeqIO

from aldiscore.main import main
from aldiscore.prediction.predictor import DifficultyPredictor
from aldiscore.scoring import pairwise, set_based


class Result(NamedTuple):
    code: int
    out: str
    err: str


@pytest.fixture
def cli(capsys):
    def _run(*argv) -> Result:
        with pytest.raises(SystemExit) as exit_info:
            main([str(arg) for arg in argv])
        out, err = capsys.readouterr()
        return Result(exit_info.value.code, out, err)

    return _run


# # # # # heuristic # # # # #

HEURISTICS = {
    "d_ssp": pairwise.SSPDistance,
    "d_seq": pairwise.DSeqDistance,
    "d_pos": pairwise.DPosDistance,
    "conf_set": set_based.ConfusionSet,
    "conf_entropy": set_based.ConfusionEntropy,
    "conf_displace": set_based.ConfusionDisplace,
}


@pytest.mark.parametrize("method", HEURISTICS)
def test_heuristic_scalar_matches_library(cli, demo_dir, demo_ensemble, method):
    result = cli("heuristic", demo_dir, "--method", method)
    assert result.code == 0, result.err
    assert float(result.out) == pytest.approx(
        HEURISTICS[method]().compute(demo_ensemble)
    )


def test_heuristic_defaults_to_d_pos_scalar(cli, demo_dir, demo_ensemble):
    result = cli("heuristic", demo_dir)
    assert result.code == 0, result.err
    assert float(result.out) == pytest.approx(
        pairwise.DPosDistance().compute(demo_ensemble)
    )


def _read_csv(text: str) -> list[list[str]]:
    return list(csv.reader(io.StringIO(text)))


@pytest.mark.parametrize("method", ["d_ssp", "d_seq", "d_pos"])
def test_heuristic_matrix_is_a_labelled_distance_matrix(
    cli, demo_dir, demo_ensemble, method
):
    result = cli("heuristic", demo_dir, "--method", method, "--out-format", "matrix")
    assert result.code == 0, result.err

    header, *rows = _read_csv(result.out)
    names = sorted(path.name for path in demo_dir.iterdir())
    assert header == ["alignment", *names]
    assert [row[0] for row in rows] == names

    matrix = np.array([[float(value) for value in row[1:]] for row in rows])
    n = len(names)
    assert matrix.shape == (n, n)
    np.testing.assert_array_equal(matrix, matrix.T)
    np.testing.assert_array_equal(np.diag(matrix), 0)
    assert np.all((0 <= matrix) & (matrix <= 1))

    # CSV carries full precision: the upper triangle is exactly the flat
    # library output, and its mean is the scalar score.
    flat = HEURISTICS[method]("flat").compute(demo_ensemble)
    np.testing.assert_array_equal(matrix[np.triu_indices(n, k=1)], flat)
    scalar = cli("heuristic", demo_dir, "--method", method)
    assert matrix[np.triu_indices(n, k=1)].mean() == pytest.approx(float(scalar.out))


def test_heuristic_flat_has_one_row_per_pair(cli, demo_dir, demo_ensemble):
    result = cli("heuristic", demo_dir, "--out-format", "flat")
    assert result.code == 0, result.err

    header, *rows = _read_csv(result.out)
    names = sorted(path.name for path in demo_dir.iterdir())
    assert header == ["alignment_x", "alignment_y", "distance"]
    assert [tuple(row[:2]) for row in rows] == list(itertools.combinations(names, 2))
    np.testing.assert_array_equal(
        [float(row[2]) for row in rows],
        pairwise.DPosDistance("flat").compute(demo_ensemble),
    )


@pytest.mark.parametrize("method", ["conf_set", "conf_entropy", "conf_displace"])
def test_heuristic_sequence_has_one_row_per_sequence_id(
    cli, demo_dir, demo_ensemble, method
):
    result = cli("heuristic", demo_dir, "--method", method, "--out-format", "sequence")
    assert result.code == 0, result.err

    header, *rows = _read_csv(result.out)
    assert header == ["sequence", "score"]
    assert [row[0] for row in rows] == [r.id for r in demo_ensemble.dataset.records]
    assert [float(row[1]) for row in rows] == HEURISTICS[method]("sequence").compute(
        demo_ensemble
    )


def test_heuristic_residue_has_one_row_per_residue(cli, demo_dir, demo_ensemble):
    result = cli(
        "heuristic", demo_dir, "--method", "conf_entropy", "--out-format", "residue"
    )
    assert result.code == 0, result.err

    header, *rows = _read_csv(result.out)
    assert header == ["sequence", "position", "score"]
    expected = [
        [record.id, str(position)]
        for record in demo_ensemble.dataset.records
        for position in range(1, len(record.seq) + 1)
    ]
    assert [row[:2] for row in rows] == expected


def test_heuristic_prints_a_table_in_a_terminal(cli, demo_dir, monkeypatch):
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    result = cli("heuristic", demo_dir, "--out-format", "matrix")
    assert result.code == 0, result.err
    assert "protein.0.fasta" in result.out
    assert "0.3883" in result.out  # rounded to 4 digits
    assert "0.38825345" not in result.out
    assert "," not in result.out


def test_heuristic_skips_hidden_files(cli, demo_dir, write_ensemble):
    ens_dir = write_ensemble(
        {path.name: _fasta_records(path) for path in demo_dir.iterdir()}
    )
    (ens_dir / ".DS_Store").write_bytes(b"\x00\x01")
    hidden = cli("heuristic", ens_dir)
    assert hidden.code == 0, hidden.err
    assert hidden.out == cli("heuristic", demo_dir).out


def _fasta_records(path):
    return [(r.id, str(r.seq)) for r in SeqIO.parse(path, "fasta")]


def test_heuristic_needs_two_alignments(cli, demo_fasta, write_ensemble):
    ens_dir = write_ensemble({demo_fasta.name: _fasta_records(demo_fasta)})
    result = cli("heuristic", ens_dir)
    assert result.code == 1
    assert "Need at least 2 alignments" in result.err
    assert result.out == ""


def test_heuristic_fails_on_empty_directory(cli, tmp_path):
    result = cli("heuristic", tmp_path)
    assert result.code == 1
    assert "No alignment files found" in result.err
    assert result.out == ""


def test_heuristic_rejects_unknown_method(cli, demo_dir):
    result = cli("heuristic", demo_dir, "--method", "d_phash")
    assert result.code == 1
    assert "Unknown method: d_phash" in result.err
    assert result.out == ""


@pytest.mark.parametrize(
    "method, out_format", [("d_pos", "residue"), ("conf_entropy", "matrix")]
)
def test_heuristic_rejects_format_of_other_mode(cli, demo_dir, method, out_format):
    result = cli("heuristic", demo_dir, "--method", method, "--out-format", out_format)
    assert result.code == 1
    assert f"Invalid output format '{out_format}'" in result.err
    assert result.out == ""


def test_heuristic_fails_on_missing_directory(cli, tmp_path):
    result = cli("heuristic", tmp_path / "missing")
    assert result.code == 1
    assert "FileNotFoundError" in result.err
    assert result.out == ""


# # # # # predict # # # # #


@pytest.fixture(scope="module")
def demo_aa_score(demo_fasta):
    return DifficultyPredictor(seed=0).predict(demo_fasta, in_type="AA")


def test_predict_matches_library(cli, demo_fasta, demo_aa_score):
    result = cli("predict", demo_fasta, "--in-type", "AA")
    assert result.code == 0, result.err
    assert float(result.out) == pytest.approx(demo_aa_score)


def test_predict_accepts_lowercase_in_type(cli, demo_fasta):
    upper = cli("predict", demo_fasta, "--in-type", "AA")
    lower = cli("predict", demo_fasta, "--in-type", "aa")
    assert lower.code == 0, lower.err
    assert lower.out == upper.out


def test_predict_requires_in_type(cli, demo_fasta):
    result = cli("predict", demo_fasta)
    assert result.code == 2
    assert "--in-type" in result.err


def test_predict_reads_other_formats(cli, demo_fasta, demo_aa_score, tmp_path):
    phylip = tmp_path / "demo.phy"
    AlignIO.write(AlignIO.read(demo_fasta, "fasta"), phylip, "phylip")
    result = cli("predict", phylip, "--in-type", "AA", "--in-format", "phylip")
    assert result.code == 0, result.err
    assert float(result.out) == pytest.approx(demo_aa_score)


def test_predict_seed_and_max_samples_are_passed_through(cli, demo_fasta):
    result = cli(
        "predict", demo_fasta, "--in-type", "AA", "--seed", 1, "--max-samples", 10
    )
    assert result.code == 0, result.err
    expected = DifficultyPredictor(seed=1, max_samples=10).predict(
        demo_fasta, in_type="AA"
    )
    assert float(result.out) == pytest.approx(expected)


def test_predict_fails_on_missing_file(cli, tmp_path):
    result = cli("predict", tmp_path / "missing.fasta", "--in-type", "AA")
    assert result.code == 1
    assert "FileNotFoundError" in result.err
    assert result.out == ""


def test_predict_clips_negative_scores_to_zero(cli, demo_fasta, monkeypatch):
    monkeypatch.setattr(DifficultyPredictor, "predict", lambda *a, **kw: -0.25)
    result = cli("predict", demo_fasta, "--in-type", "AA")
    assert result.code == 0, result.err
    assert result.out == "0"


@pytest.fixture
def duplicate_id_dir(write_ensemble):
    records = [("x", "AC-GT"), ("x", "ACG-T"), ("y", "ACGT-")]
    return write_ensemble({"a.fasta": records, "b.fasta": records[::-1]})


@pytest.mark.parametrize("out_format", ["sequence", "residue"])
def test_heuristic_rejects_duplicate_ids_for_per_sequence_output(
    cli, duplicate_id_dir, out_format
):
    result = cli(
        "heuristic",
        duplicate_id_dir,
        "--method",
        "conf_set",
        "--out-format",
        out_format,
    )
    assert result.code == 1
    assert "Sequence IDs are not unique" in result.err
    assert result.out == ""


@pytest.mark.parametrize(
    "method, out_format", [("conf_set", "scalar"), ("d_pos", "matrix")]
)
def test_duplicate_ids_do_not_affect_other_formats(
    cli, duplicate_id_dir, method, out_format
):
    result = cli(
        "heuristic", duplicate_id_dir, "--method", method, "--out-format", out_format
    )
    assert result.code == 0, result.err


# # # # # logging # # # # #


@pytest.fixture(scope="module")
def fasta_with_warning(demo_fasta, tmp_path_factory):
    """Demo sequences plus "U", which BLOSUM62 has no row for (logs a warning)."""
    path = tmp_path_factory.mktemp("warn") / "with_u.fasta"
    records = [(r.id, str(r.seq)) for r in SeqIO.parse(demo_fasta, "fasta")]
    path.write_text("".join(f">{i}\n{s[:5]}U{s[5:]}\n" for i, s in records))
    return path


def test_warnings_go_to_stderr_and_stdout_holds_only_the_score(cli, fasta_with_warning):
    result = cli("predict", fasta_with_warning, "--in-type", "AA")
    assert result.code == 0, result.err
    assert 0.0 <= float(result.out) <= 1.0
    assert "WARNING: Characters 'U'" in result.err


def test_verbose_shows_progress_on_stderr(cli, demo_dir):
    quiet = cli("heuristic", demo_dir, "--method", "conf_entropy")
    verbose = cli("heuristic", demo_dir, "--method", "conf_entropy", "-v")
    assert verbose.code == 0, verbose.err
    assert verbose.out == quiet.out
    assert quiet.err == "\n"
    assert "100%" in verbose.err  # tqdm progress bar


def test_verbose_shows_info_messages(cli, demo_fasta, monkeypatch):
    def predict_and_log(*args, **kwargs):
        logging.getLogger("aldiscore.prediction").info("feature skipped")
        return 0.5

    monkeypatch.setattr(DifficultyPredictor, "predict", predict_and_log)
    assert "feature skipped" not in cli("predict", demo_fasta, "--in-type", "AA").err
    verbose = cli("predict", demo_fasta, "--in-type", "AA", "--verbose")
    assert "INFO: feature skipped" in verbose.err
    assert verbose.out == "0.5"


def test_cli_removes_its_log_handler_on_exit(cli, demo_dir):
    logger = logging.getLogger("aldiscore")
    handlers, level = list(logger.handlers), logger.level
    cli("heuristic", demo_dir, "-v")
    assert logger.handlers == handlers
    assert logger.level == level


def test_heuristic_names_the_file_it_cannot_read(cli, demo_dir, write_ensemble):
    ens_dir = write_ensemble(
        {path.name: _fasta_records(path) for path in demo_dir.iterdir()}
    )
    (ens_dir / "demo.ipynb").write_text('{\n "cells": []\n}\n')
    result = cli("heuristic", ens_dir)
    assert result.code == 1
    assert "Could not read" in result.err
    assert "demo.ipynb" in result.err
    assert result.out == ""
