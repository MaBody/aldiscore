import numpy as np
import pytest

from aldiscore.constants.constants import GAP_CODE
from aldiscore.enums.enums import PositionalEncodingEnum
from aldiscore.scoring import encoding, pairwise, set_based

# Encodings that add a per-sequence offset to every code.
OFFSET_ENCODINGS = [
    PositionalEncodingEnum.UNIFORM,
    PositionalEncodingEnum.SEQUENCE,
    PositionalEncodingEnum.POSITION,
]

# The example from the encode_positions docstring.
EXAMPLE_MSA = np.array([list("aba--c"), list("-b-bcb")])
EXAMPLE_CODES = {
    PositionalEncodingEnum.UNIFORM: [
        [11, 12, 13, -1, -1, 14],
        [-1, 21, -1, 22, 23, 24],
    ],
    PositionalEncodingEnum.SEQUENCE: [
        [11, 12, 13, -11, -11, 14],
        [-21, 21, -21, 22, 23, 24],
    ],
    PositionalEncodingEnum.POSITION: [
        [11, 12, 13, -13, -13, 14],
        [-20, 21, -21, 22, 23, 24],
    ],
}


@pytest.mark.parametrize("enc", OFFSET_ENCODINGS, ids=str)
def test_docstring_example(enc):
    codes = encoding.encode_positions(EXAMPLE_MSA, enc)
    assert codes.dtype == np.int32
    np.testing.assert_array_equal(codes, EXAMPLE_CODES[enc])


@pytest.mark.parametrize(
    "n_seqs, L_max, offset, dtype",
    [
        # Rows of the limits table in the PR: offset 10**5 for 9,998 to 99,997 residues.
        (21_474, 10_000, 10**5, np.int32),
        (21_475, 10_000, 10**5, np.int64),
        # offset 10**4 for 998 to 9,997 residues.
        (214_747, 9_997, 10**4, np.int32),
        (214_748, 9_997, 10**4, np.int64),
    ],
)
def test_code_layout_switches_to_int64_at_the_int32_limit(n_seqs, L_max, offset, dtype):
    assert encoding._code_layout(n_seqs, L_max) == (offset, dtype)


@pytest.mark.parametrize("enc", OFFSET_ENCODINGS, ids=str)
def test_codes_use_the_dtype_of_the_layout(enc, monkeypatch):
    # An int32 overflow needs inputs of several gigabytes. Forcing int64 on a
    # small input checks that encode_positions follows the layout's dtype.
    layout = encoding._code_layout
    monkeypatch.setattr(
        encoding, "_code_layout", lambda *args: (layout(*args)[0], np.int64)
    )
    codes = encoding.encode_positions(EXAMPLE_MSA, enc)
    assert codes.dtype == np.int64
    np.testing.assert_array_equal(codes, EXAMPLE_CODES[enc])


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


def test_gapped_index_mapping_lists_the_residue_columns_of_each_sequence():
    msa = np.array([list("ACGT"), list("A-GT")])
    mapping = encoding.gapped_index_mapping(msa)
    assert [m.tolist() for m in mapping] == [[0, 1, 2, 3], [0, 2, 3]]
    assert all(m.dtype == np.int32 for m in mapping)
