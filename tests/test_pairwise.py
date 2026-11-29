import itertools

import numpy as np
import pytest
from Bio import SeqIO

from aldiscore.datastructures.ensemble import Ensemble
from aldiscore.scoring import pairwise

METRICS = [pairwise.SSPDistance, pairwise.DSeqDistance, pairwise.DPosDistance]

# Scores of the demo ensemble at the time the tests were written. A change here
# means the metric itself changed, which should never happen silently.
DEMO_SCALARS = {
    pairwise.SSPDistance: 0.49739449499963223,
    pairwise.DSeqDistance: 0.34854477303420334,
    pairwise.DPosDistance: 0.423033284642027,
}


def test_tiny_ensemble_matches_hand_computed_scores(tiny_ensemble):
    # s2's C is aligned to s1/s3's C in one alignment and to their G in the other.
    # d_pos/d_seq: 6 of 22 (residue, other sequence) homologies differ.
    # d_SSP: 16 shared residue pairs out of a union of 24.
    assert pairwise.DPosDistance().compute(tiny_ensemble) == pytest.approx(6 / 22)
    assert pairwise.DSeqDistance().compute(tiny_ensemble) == pytest.approx(6 / 22)
    assert pairwise.SSPDistance().compute(tiny_ensemble) == pytest.approx(1 - 16 / 24)


@pytest.mark.parametrize("metric", METRICS, ids=lambda m: m.name)
def test_demo_scalar_is_stable(metric, demo_ensemble):
    assert metric().compute(demo_ensemble) == pytest.approx(
        DEMO_SCALARS[metric], rel=1e-12
    )


@pytest.mark.parametrize("metric", METRICS, ids=lambda m: m.name)
def test_identical_alignments_have_zero_distance(metric, demo_ensemble):
    ensemble = Ensemble([demo_ensemble.alignments[0]] * 3)
    assert metric().compute(ensemble) == 0.0


@pytest.mark.parametrize("metric", METRICS, ids=lambda m: m.name)
def test_distance_is_symmetric_and_bounded(metric, demo_ensemble):
    for x, y in itertools.combinations(demo_ensemble.alignments, 2):
        d_xy = metric().compute_similarity(x, y)
        assert d_xy == pytest.approx(metric().compute_similarity(y, x))
        assert 0.0 <= d_xy <= 1.0


@pytest.mark.parametrize("metric", METRICS, ids=lambda m: m.name)
def test_output_formats_agree(metric, demo_ensemble):
    scalar = metric("scalar").compute(demo_ensemble)
    flat = metric("flat").compute(demo_ensemble)
    matrix = metric("matrix").compute(demo_ensemble)

    n = len(demo_ensemble.alignments)
    assert flat.shape == (n * (n - 1) // 2,)
    assert scalar == pytest.approx(flat.mean())

    assert matrix.shape == (n, n)
    assert matrix.dtype == np.float64
    np.testing.assert_array_equal(matrix, matrix.T)
    np.testing.assert_array_equal(np.diag(matrix), 0)
    # Upper triangle in row-major order is the order of the flat output.
    np.testing.assert_array_equal(matrix[np.triu_indices(n, k=1)], flat)


@pytest.mark.parametrize("metric", METRICS, ids=lambda m: m.name)
def test_reference_score_is_mean_distance_to_reference(metric, demo_ensemble):
    reference = demo_ensemble.alignments[0]
    matrix = metric("matrix").compute(demo_ensemble)
    score = metric().compute(demo_ensemble, reference=reference)
    # Row 0 holds the distances of every alignment to alignment 0 (itself included).
    assert score == pytest.approx(matrix[0].mean())


@pytest.mark.parametrize("metric", METRICS, ids=lambda m: m.name)
def test_reference_flat_has_one_distance_per_alignment(metric, demo_ensemble):
    reference = demo_ensemble.alignments[0]
    matrix = metric("matrix").compute(demo_ensemble)
    flat = metric("flat").compute(demo_ensemble, reference=reference)
    assert flat.shape == (len(demo_ensemble.alignments),)
    np.testing.assert_allclose(flat, matrix[0])


def test_reference_rejects_matrix_format(demo_ensemble):
    with pytest.raises(AssertionError):
        pairwise.DPosDistance("matrix").compute(
            demo_ensemble, reference=demo_ensemble.alignments[0]
        )


@pytest.mark.parametrize("metric", METRICS, ids=lambda m: m.name)
def test_sequence_order_in_files_does_not_matter(metric, demo_dir, write_ensemble):
    # Alignments sort their sequences on load. Shuffling the records inside
    # each file must therefore give exactly the same score.
    rng = np.random.default_rng(0)
    shuffled = {}
    for path in sorted(demo_dir.iterdir()):
        records = [(r.id, str(r.seq)) for r in SeqIO.parse(path, "fasta")]
        shuffled[path.name] = [records[i] for i in rng.permutation(len(records))]

    original = metric().compute(Ensemble.load(demo_dir))
    assert metric().compute(Ensemble.load(write_ensemble(shuffled))) == original
