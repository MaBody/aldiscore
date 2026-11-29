import pytest

from aldiscore.datastructures.alignment import Alignment
from aldiscore.datastructures.ensemble import Ensemble


def test_load_reads_every_file_in_name_order(write_ensemble):
    # Different lengths make the files distinguishable after loading.
    ens_dir = write_ensemble(
        {
            "b.fasta": [("s1", "ACGT--"), ("s2", "AC--GT")],
            "a.fasta": [("s1", "ACGT"), ("s2", "ACGT")],
            "c.fasta": [("s1", "ACGT-"), ("s2", "AC-GT")],
        }
    )
    ensemble = Ensemble.load(ens_dir)
    assert [a.shape for a in ensemble.alignments] == [(2, 4), (2, 6), (2, 5)]


def test_sequences_are_sorted_by_id(write_ensemble):
    ens_dir = write_ensemble(
        {"a.fasta": [("s3", "GG-G"), ("s1", "AAAA"), ("s2", "C-CC")]}
    )
    ensemble = Ensemble.load(ens_dir)

    assert [r.id for r in ensemble.alignments[0].msa] == ["s1", "s2", "s3"]
    assert [r.id for r in ensemble.dataset.records] == ["s1", "s2", "s3"]


def test_duplicate_ids_fall_back_to_sequence_content(write_ensemble):
    # IDs are not unique, so the ungapped sequences decide the order.
    ens_dir = write_ensemble({"a.fasta": [("x", "GG-G"), ("x", "AAAA"), ("x", "C-CC")]})
    ensemble = Ensemble.load(ens_dir)
    assert [str(r.seq) for r in ensemble.dataset.records] == ["AAAA", "CCC", "GGG"]


def test_dataset_holds_ungapped_sequences(write_ensemble):
    ens_dir = write_ensemble({"a.fasta": [("s1", "A-C-G"), ("s2", "ACG--")]})
    dataset = Ensemble.load(ens_dir).dataset

    assert [str(r.seq) for r in dataset.records] == ["ACG", "ACG"]
    assert dataset._sequence_lengths == [3, 3]


def test_data_type_is_passed_through(write_ensemble):
    ens_dir = write_ensemble({"a.fasta": [("s1", "ACGT"), ("s2", "ACGT")]})
    assert Ensemble.load(ens_dir).data_type is None
    assert Ensemble.load(ens_dir, in_type="DNA").data_type == "DNA"


def test_alignments_are_named_after_their_files(write_ensemble):
    ens_dir = write_ensemble({"b.fasta": [("s1", "AC")], "a.fasta": [("s1", "AC")]})
    ensemble = Ensemble.load(ens_dir)
    assert ensemble.names == ["a.fasta", "b.fasta"]
    assert [a.name for a in ensemble.alignments] == ["a.fasta", "b.fasta"]


def test_names_are_none_for_unnamed_alignments(demo_ensemble):
    unnamed = Ensemble([Alignment(a.msa) for a in demo_ensemble.alignments[:2]])
    assert unnamed.names == [None, None]


def test_load_accepts_a_string_path(write_ensemble):
    ens_dir = write_ensemble({"a.fasta": [("s1", "AC")], "b.fasta": [("s1", "AC")]})
    assert Ensemble.load(str(ens_dir)).names == ["a.fasta", "b.fasta"]


def test_load_skips_hidden_files_and_directories(write_ensemble):
    ens_dir = write_ensemble({"a.fasta": [("s1", "AC")], "b.fasta": [("s1", "AC")]})
    (ens_dir / ".DS_Store").write_bytes(b"\x00\x01")
    (ens_dir / "notes").mkdir()
    assert Ensemble.load(ens_dir).names == ["a.fasta", "b.fasta"]


def test_load_rejects_an_empty_directory(tmp_path):
    with pytest.raises(ValueError, match="No alignment files found"):
        Ensemble.load(tmp_path)


def test_load_names_the_file_it_cannot_read(write_ensemble):
    ens_dir = write_ensemble({"a.fasta": [("s1", "AC")], "b.fasta": [("s1", "AC")]})
    (ens_dir / "notes.ipynb").write_text('{\n "cells": []\n}\n')
    with pytest.raises(
        ValueError, match=r"Could not read '.*notes\.ipynb' as 'fasta'"
    ) as e:
        Ensemble.load(ens_dir)
    # Biopython's reason stays available as the cause.
    assert "comments at the beginning" in str(e.value.__cause__)
