import numpy as np
import pytest
from Bio import SeqIO

from aldiscore.datastructures.ensemble import Ensemble
from aldiscore.scoring import pairwise, set_based

SCORES = [
    set_based.ConfusionSet,
    set_based.ConfusionEntropy,
    set_based.ConfusionDisplace,
]

# Scores of the demo ensemble at the time the tests were written. A change here
# means the score itself changed, which should never happen silently.
DEMO_SCALARS = {
    set_based.ConfusionSet: 0.33005356043693557,
    set_based.ConfusionEntropy: 0.3742146871758933,
    set_based.ConfusionDisplace: 0.12681854154444624,
}


def test_tiny_ensemble_matches_hand_computed_scores(tiny_ensemble):
    # With two alignments, a replication set either agrees or not, so set size
    # and entropy both reduce to the share of differing homologies (d_pos).
    assert set_based.ConfusionSet().compute(tiny_ensemble) == pytest.approx(6 / 22)
    assert set_based.ConfusionEntropy().compute(tiny_ensemble) == pytest.approx(6 / 22)
    # Only s2's C moves, by one position: its spread exceeds the first of 7
    # thresholds (0) in both of its replication sets -> 1/7, averaged over 11 residues.
    assert set_based.ConfusionDisplace().compute(tiny_ensemble) == pytest.approx(1 / 77)


@pytest.mark.parametrize("score", SCORES, ids=lambda s: s.__name__)
def test_demo_scalar_is_stable(score, demo_ensemble):
    assert score().compute(demo_ensemble) == pytest.approx(
        DEMO_SCALARS[score], rel=1e-12
    )


@pytest.mark.parametrize("score", SCORES, ids=lambda s: s.__name__)
def test_identical_alignments_have_zero_confusion(score, demo_ensemble):
    ensemble = Ensemble([demo_ensemble.alignments[0]] * 3)
    assert score().compute(ensemble) == 0.0


@pytest.mark.parametrize(
    "score",
    [set_based.ConfusionSet, set_based.ConfusionEntropy],
    ids=lambda s: s.__name__,
)
def test_two_alignments_reduce_to_d_pos(score, demo_ensemble):
    ensemble = Ensemble(demo_ensemble.alignments[:2])
    assert score().compute(ensemble) == pytest.approx(
        pairwise.DPosDistance().compute(ensemble)
    )


@pytest.mark.parametrize("score", SCORES, ids=lambda s: s.__name__)
def test_output_formats_agree(score, demo_ensemble):
    scalar = score(out_format="scalar").compute(demo_ensemble)
    per_sequence = score(out_format="sequence").compute(demo_ensemble)
    per_residue = score(out_format="residue").compute(demo_ensemble)

    records = demo_ensemble.dataset.records
    assert len(per_sequence) == len(per_residue) == len(records)
    for record, seq_score, residues in zip(records, per_sequence, per_residue):
        assert len(residues) == len(record.seq)
        assert seq_score == pytest.approx(np.mean(residues))

    all_residues = np.concatenate(per_residue)
    assert np.all((0.0 <= all_residues) & (all_residues <= 1.0))
    # The scalar averages over residues, not over sequences.
    assert scalar == pytest.approx(all_residues.mean())


@pytest.mark.parametrize("score", SCORES, ids=lambda s: s.__name__)
def test_reference_score_averages_over_pairs_with_reference(score, demo_ensemble):
    reference = demo_ensemble.alignments[0]
    expected = np.mean(
        [score().compute(Ensemble([a, reference])) for a in demo_ensemble.alignments]
    )
    assert score().compute(demo_ensemble, reference=reference) == pytest.approx(
        expected
    )


@pytest.mark.parametrize("score", SCORES, ids=lambda s: s.__name__)
def test_sequence_order_in_files_does_not_matter(score, demo_dir, write_ensemble):
    rng = np.random.default_rng(0)
    shuffled = {}
    for path in sorted(demo_dir.iterdir()):
        records = [(r.id, str(r.seq)) for r in SeqIO.parse(path, "fasta")]
        shuffled[path.name] = [records[i] for i in rng.permutation(len(records))]

    original = score().compute(Ensemble.load(demo_dir))
    assert score().compute(Ensemble.load(write_ensemble(shuffled))) == original


@pytest.mark.parametrize("score", SCORES, ids=lambda s: s.__name__)
def test_format_keyword_is_a_deprecated_alias(score, demo_ensemble):
    with pytest.warns(DeprecationWarning, match="use 'out_format'"):
        old = score(format="sequence")
    assert old.compute(demo_ensemble) == score(out_format="sequence").compute(
        demo_ensemble
    )
