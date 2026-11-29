import numpy as np
from aldiscore.enums.enums import PositionalEncodingEnum
from aldiscore.constants.constants import GAP_CHAR, GAP_CODE


def gapped_index_mapping(A: np.ndarray):
    # Column indices of an alignment fit into int32 for up to 2**31 columns.
    msa_idx = np.arange(A.shape[1], dtype=np.int32)
    Q = []
    # Compute the indices of sites in the alignment
    for seq in A:
        Q_k = msa_idx[seq != GAP_CHAR]
        Q.append(Q_k)
    return Q


def _code_layout(n_seqs: int, L_max: int):
    """
    Offset between the codes of consecutive sequences, and the integer type that holds all codes.

    The number of non-consecutive gap regions in a sequence is bounded by L_max + 1
    --> The smallest L_max + 1 positions are reserved for the position in the sequence
    --> All larger positions are used for the sequence index k
    """
    offset = 10 ** int(np.ceil(np.log10(L_max + 2)))
    # Codes reach offset * n_seqs + L_max in absolute value. int32 keeps the code
    # arrays small, but casting a larger code to int32 clips it and sequences
    # beyond the limit would share codes.
    max_code = offset * n_seqs + L_max
    dtype = np.int32 if max_code <= np.iinfo(np.int32).max else np.int64
    return offset, dtype


def encode_positions(A: np.ndarray, encoding: PositionalEncodingEnum):
    """
    Encodes MSA as whole numbers (sites positive, gaps negative) for efficient homology set comparison.

    Parameters
    ----------
    A : np.ndarray
        Alignment in array form.
    encoding : PositionalEncodingEnum
        - "uniform"  --> encode all gaps with "-1"
        - "sequence" --> encode all gaps in the same sequence identically
        - "position" --> encode each gap region in a sequence with the index of site to the left
        - "raw"      --> encode each char with its unicode number
        - "gap_regions" --> encode each gap with the length of the gap region it belongs to

    Returns
    -------
    np.ndarray
        Codes with the shape of `A`, as np.int32, or np.int64 if the codes do not fit into np.int32.

    Example
    -------
    .. code-block:: python

      [["a", "b", "a", "-", "-", "c"],
       ["-", "b", "-", "b", "c", "b"]]
      # uniform
      [[ 11,  12,  13,  -1,  -1,  14],
       [ -1,  21,  -1,  22,  23,  24]]
      # sequence
      [[ 11,  12,  13, -11, -11,  14],
       [-21,  21, -21,  22,  23,  24]]
      # position
      [[ 11,  12,  13, -13, -13,  14],
       [-20,  21, -21,  22,  23,  24]]
      # raw
      [[ 97,  98,  97,  -1,  -1,  99],
       [ -1,  98,  -1,  98,  99,  98]]
      # gap_regions
      [[ 0,    0,   0,   2,   2,   0],
       [ 1,    0,   1,   0,   0,   0]]

    """
    gap_mask = A == GAP_CHAR

    L_max = int((~gap_mask).sum(axis=1).max())
    offset_magnitude, int_dtype = _code_layout(len(A), L_max)
    site_codes = np.zeros(A.shape, dtype=int_dtype)
    seq_offsets = offset_magnitude * np.arange(1, len(A) + 1, dtype=int_dtype)
    seq_offsets = seq_offsets[:, np.newaxis]
    site_encoding = (~gap_mask).cumsum(axis=1, dtype=int_dtype) + seq_offsets

    if encoding == PositionalEncodingEnum.UNIFORM:
        gap_encoding = -gap_mask.astype(int_dtype)

    elif encoding == PositionalEncodingEnum.SEQUENCE:
        gap_encoding = -gap_mask.astype(int_dtype) - seq_offsets

    elif encoding == PositionalEncodingEnum.POSITION:
        gap_encoding = -(~gap_mask).cumsum(axis=1, dtype=int_dtype) - seq_offsets

    elif encoding == PositionalEncodingEnum.RAW:
        code_func = np.vectorize(ord)
        site_codes = code_func(A)
        site_codes[A == GAP_CHAR] = GAP_CODE
        site_codes = site_codes.astype(int_dtype)
        return site_codes

    elif encoding == PositionalEncodingEnum.GAP_REGIONS:
        # gap_ends contains True if after a gap there is a normal site (i.e., the ends of gapped regions)
        gap_ends = np.diff(gap_mask, n=1, axis=1, append=0) == -1
        # gap_counts contains an incrementing counter for gapped positions in each sequence
        gap_counts = gap_mask.cumsum(axis=1)
        # Set all positions to zero that are not the end of a gap region
        gap_counts[~gap_ends] = 0
        # For each gap region, the last gap now holds the count of all gaps up to that point
        # Right-shift the gap end counters (counts[i] = counts_shifted[i+1])
        gap_end_counts_shifted = np.roll(gap_counts, shift=1, axis=1)
        # Set the first position to zero (no preceding gap regions)
        gap_end_counts_shifted[:, 0] = 0
        # Forward fill the values: now position i holds the cumulative gap count prior to the current gap region
        gap_end_counts_shifted = _ffill_numpy_2d_axis_1(gap_end_counts_shifted, val=0)
        # Compute the length of the gap regions at their last position
        site_codes = gap_counts - gap_end_counts_shifted
        # Remove all positions that are not gap region ends
        site_codes[~gap_ends] = 0
        # Backward fill with gap region end values
        site_codes = _ffill_numpy_2d_axis_1(site_codes[:, ::-1], val=0)[:, ::-1]
        # Remove values at non-gap sites
        site_codes[~gap_mask] = 0
        # At each gap, A_code now contains the length of the current gap region at every gap position
        site_codes = site_codes.astype(int_dtype)
        return site_codes

    else:
        raise ValueError(encoding)

    site_codes = np.where(gap_mask, gap_encoding, site_encoding).astype(int_dtype)
    return site_codes


def _ffill_numpy_2d_axis_1(A: np.ndarray, val):
    axis = 1
    """Forward fill A where A == val for 2d array along axis 1."""
    mask = A == val
    idx = np.where(~mask, np.arange(mask.shape[axis]), 0)
    idx = np.maximum.accumulate(idx, axis=axis)
    out = A[np.arange(idx.shape[0])[:, np.newaxis], idx]
    return out


def _ffill_numpy_3d_axis_2(A: np.ndarray, val):
    """Forward fill A where A == val for 3d array along axis 2."""
    axis = 2
    mask = A == val
    idx = np.where(~mask, np.arange(mask.shape[axis]), 0)
    idx = np.maximum.accumulate(idx, axis=axis)
    out = A[
        np.arange(idx.shape[0])[:, np.newaxis, np.newaxis],
        np.arange(idx.shape[1])[np.newaxis, :, np.newaxis],
        idx,
    ]
    return out
