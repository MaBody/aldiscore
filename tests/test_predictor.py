from pathlib import Path

import lightgbm as lgb
import numpy as np
import pytest
from Bio import SeqIO

from aldiscore import ROOT
from aldiscore.prediction.predictor import DifficultyPredictor

# Prediction for the demo file at the time the tests were written. A change
# means the features or the model changed, which should never happen silently.
DEMO_AA_SCORE = 0.6088885560600175


def test_predict_returns_score(demo_fasta):
    score = DifficultyPredictor(model="aa", seed=0).predict(demo_fasta, in_type="AA")
    assert isinstance(score, (float, np.floating))
    assert score == pytest.approx(DEMO_AA_SCORE, rel=1e-9)


def test_predict_is_seed_reproducible(demo_fasta):
    first = DifficultyPredictor(model="aa", seed=0).predict(demo_fasta, in_type="AA")
    second = DifficultyPredictor(model="aa", seed=0).predict(demo_fasta, in_type="AA")
    assert first == second


def test_default_model_follows_in_type(demo_fasta, dna_seqs):
    explicit_aa = DifficultyPredictor(model="aa", seed=0).predict(
        demo_fasta, in_type="AA"
    )
    default_aa = DifficultyPredictor(seed=0).predict(demo_fasta, in_type="AA")
    assert default_aa == explicit_aa

    explicit_dna = DifficultyPredictor(model="dna", seed=0).predict(
        dna_seqs, in_type="DNA"
    )
    default_dna = DifficultyPredictor(seed=0).predict(dna_seqs, in_type="DNA")
    assert default_dna == explicit_dna
    assert default_dna != default_aa


@pytest.mark.parametrize(
    "model",
    [
        "aa",
        "v1.0_aa",
        ROOT / "models" / "v1.0_aa.txt",
        str(ROOT / "models" / "v1.0_aa.txt"),
        lgb.Booster(model_file=ROOT / "models" / "v1.0_aa.txt"),
    ],
    ids=["alias", "version", "path", "path-str", "booster"],
)
def test_every_way_to_pass_the_model_gives_the_same_score(model, demo_fasta):
    score = DifficultyPredictor(model=model, seed=0).predict(demo_fasta, in_type="AA")
    assert score == pytest.approx(DEMO_AA_SCORE, rel=1e-9)


def test_every_input_form_gives_the_same_score(demo_fasta):
    # The demo file is aligned: predict() drops the gaps, so the ungapped
    # sequences must give the same score as the file itself.
    records = list(SeqIO.parse(demo_fasta, "fasta"))
    inputs = {
        "path": Path(demo_fasta),
        "path-str": str(demo_fasta),
        "records": records,
        "strings": [str(r.seq).replace("-", "") for r in records],
    }
    predictor = DifficultyPredictor(model="aa", seed=0)
    scores = {
        name: predictor.predict(seqs, in_type="AA") for name, seqs in inputs.items()
    }
    assert scores == pytest.approx({name: DEMO_AA_SCORE for name in inputs}, rel=1e-9)


@pytest.mark.parametrize("sequences", [[], "not-a-file.fasta", [1, 2, 3]], ids=repr)
def test_unsupported_input_is_rejected(sequences):
    with pytest.raises((ValueError, FileNotFoundError)):
        DifficultyPredictor(model="aa", seed=0).predict(sequences, in_type="AA")
