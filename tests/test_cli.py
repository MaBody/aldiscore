"""
CLI contract: arguments, exit codes, and what goes to stdout and stderr.

Runs `main()` in-process. test_cli_smoke.py covers the real entry point.
"""

from typing import NamedTuple

import pytest
from Bio import AlignIO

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


@pytest.mark.xfail(
    strict=True, reason="non-scalar output crashes on the negative-score clip"
)
@pytest.mark.parametrize(
    "method, out_format",
    [
        ("d_pos", "flat"),
        ("d_pos", "matrix"),
        ("conf_entropy", "sequence"),
        ("conf_entropy", "residue"),
    ],
)
def test_heuristic_non_scalar_formats_succeed(cli, demo_dir, method, out_format):
    result = cli("heuristic", demo_dir, "--method", method, "--out-format", out_format)
    assert result.code == 0, result.err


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
