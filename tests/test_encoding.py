import numpy as np
import pytest

from aldiscore.constants.constants import GAP_CHAR, GAP_CODE
from aldiscore.enums.enums import PositionalEncodingEnum
from aldiscore.scoring import encoding, pairwise, set_based

# Encodings that add a per-sequence offset to every code.
OFFSET_ENCODINGS = [
    PositionalEncodingEnum.UNIFORM,
    PositionalEncodingEnum.SEQUENCE,
    PositionalEncodingEnum.POSITION,
]


def _msa(n_seqs: int, length: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    msa = rng.choice(list("ACGT"), size=(n_seqs, length))
    msa[rng.random(msa.shape) < 0.2] = GAP_CHAR
    return msa


@pytest.mark.parametrize("enc", OFFSET_ENCODINGS, ids=str)
def test_codes_widen_instead_of_overflowing(enc):
    # 400 sequences with up to 60 residues need codes up to ~400 * 100,
    # more than int16 holds. Real inputs hit the same limit with int32,
    # e.g. 22,000 sequences of 10,000 residues.
    msa = _msa(400, 60)
    codes = encoding.encode_positions(msa, enc, int_dtype=np.int16)
    reference = encoding.encode_positions(msa, enc, int_dtype=np.int64)
    assert codes.dtype == np.int64
    np.testing.assert_array_equal(codes, reference)


@pytest.mark.parametrize("enc", OFFSET_ENCODINGS, ids=str)
def test_codes_keep_the_requested_dtype_when_they_fit(enc):
    codes = encoding.encode_positions(_msa(20, 60), enc)
    assert codes.dtype == np.int32


SCORES = [
    pairwise.SSPDistance,
    pairwise.DSeqDistance,
    pairwise.DPosDistance,
    set_based.ConfusionSet,
    set_based.ConfusionEntropy,
    set_based.ConfusionDisplace,
]


@pytest.mark.parametrize("score", SCORES, ids=lambda s: s.__name__)
def test_scores_do_not_depend_on_the_range_of_the_codes(
    score, demo_ensemble, monkeypatch
):
    # Inputs large enough to need int64 codes would take gigabytes, so this
    # shifts the codes of the demo ensemble beyond int32 instead. The shift is
    # not a multiple of 2**32, so an int32 copy of the codes would flip signs.
    expected = score().compute(demo_ensemble)
    encode = encoding.encode_positions
    shift = 3 * 10**9

    def shifted(*args, **kwargs):
        codes = encode(*args, **kwargs).astype(np.int64)
        gaps = np.where(codes == GAP_CODE, codes, codes - shift)
        return np.where(codes > 0, codes + shift, gaps)

    monkeypatch.setattr(encoding, "encode_positions", shifted)
    assert score().compute(demo_ensemble) == pytest.approx(expected, rel=1e-12)
