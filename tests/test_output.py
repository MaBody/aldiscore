import csv
import io

import pytest

from aldiscore.datastructures.alignment import Alignment
from aldiscore.datastructures.ensemble import Ensemble
from aldiscore.output import (
    alignment_labels,
    heuristic_table,
    sequence_labels,
    write_csv,
    write_pretty,
)
from aldiscore.scoring import pairwise, set_based


def test_flat_rows_name_both_alignments_of_each_pair(tiny_ensemble):
    flat = pairwise.DPosDistance("flat").compute(tiny_ensemble)
    header, rows = heuristic_table(flat, "flat", tiny_ensemble)
    assert header == ["alignment_x", "alignment_y", "distance"]
    assert rows == [["a.fasta", "b.fasta", pytest.approx(6 / 22)]]


def test_matrix_rows_and_columns_are_named(tiny_ensemble):
    matrix = pairwise.DPosDistance("matrix").compute(tiny_ensemble)
    header, rows = heuristic_table(matrix, "matrix", tiny_ensemble)
    assert header == ["alignment", "a.fasta", "b.fasta"]
    assert [row[0] for row in rows] == ["a.fasta", "b.fasta"]
    assert rows[0][1:] == [0.0, pytest.approx(6 / 22)]


def test_sequence_rows_are_labelled_with_ids(tiny_ensemble):
    scores = set_based.ConfusionEntropy("sequence").compute(tiny_ensemble)
    header, rows = heuristic_table(scores, "sequence", tiny_ensemble)
    assert header == ["sequence", "score"]
    assert [row[0] for row in rows] == ["s1", "s2", "s3"]


def test_residue_rows_count_positions_from_one(tiny_ensemble):
    scores = set_based.ConfusionEntropy("residue").compute(tiny_ensemble)
    header, rows = heuristic_table(scores, "residue", tiny_ensemble)
    assert header == ["sequence", "position", "score"]
    # s2 is "ACT": only its C (position 2) is aligned differently.
    assert [row for row in rows if row[0] == "s2"] == [
        ["s2", 1, 0.0],
        ["s2", 2, 1.0],
        ["s2", 3, 0.0],
    ]
    assert len(rows) == 4 + 3 + 4


def test_unknown_format_has_no_table(tiny_ensemble):
    with pytest.raises(ValueError, match="No table layout"):
        heuristic_table(0.5, "scalar", tiny_ensemble)


def _ensemble_with_names(base: Ensemble, names) -> Ensemble:
    msa = base.alignments[0].msa
    return Ensemble([Alignment(msa, name=name) for name in names])


def test_alignment_labels_are_positions_if_no_alignment_is_named(tiny_ensemble):
    ensemble = _ensemble_with_names(tiny_ensemble, [None, None, None])
    assert alignment_labels(ensemble) == ["0", "1", "2"]


def test_unnamed_alignments_get_bracketed_positions_next_to_named_ones(tiny_ensemble):
    ensemble = _ensemble_with_names(tiny_ensemble, ["a.fasta", None, "c.fasta"])
    assert alignment_labels(ensemble) == ["a.fasta", "<1>", "c.fasta"]


def test_duplicate_alignment_names_are_rejected(tiny_ensemble):
    ensemble = _ensemble_with_names(tiny_ensemble, ["a.fasta", "a.fasta"])
    with pytest.raises(ValueError, match=r"Alignment names are not unique.*a\.fasta"):
        alignment_labels(ensemble)


def test_duplicate_sequence_ids_are_rejected(write_ensemble):
    ens_dir = write_ensemble({"a.fasta": [("x", "GG"), ("x", "AA"), ("y", "CC")]})
    with pytest.raises(ValueError, match=r"Sequence IDs are not unique.*\['x'\]"):
        sequence_labels(Ensemble.load(ens_dir))


def test_csv_keeps_full_precision():
    stream = io.StringIO()
    write_csv((["alignment", "a"], [["a", 1 / 3]]), stream)
    assert list(csv.reader(io.StringIO(stream.getvalue()))) == [
        ["alignment", "a"],
        ["a", repr(1 / 3)],
    ]


def test_pretty_table_rounds_and_keeps_labels_whole():
    stream = io.StringIO()
    long_name = "a_rather_long_alignment_file_name.fasta"
    write_pretty((["alignment", "score"], [[long_name, 1 / 3]]), stream)
    out = stream.getvalue()
    assert long_name in out
    assert "0.3333" in out
    assert repr(1 / 3) not in out
