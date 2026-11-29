"""
Format non-scalar heuristic scores as labelled tables for the command line.

Rows carry the alignment file names and sequence IDs. The ensemble loads files
in name order and sorts the sequences of every alignment, so without labels the
order of the scores would have to be reconstructed by the reader.

`write_table` prints CSV when stdout is redirected or piped, and a rounded
table when stdout is a terminal. Both show the same rows.
"""

import csv
import itertools
from typing import List, TextIO, Tuple

from aldiscore.datastructures.ensemble import Ensemble

# (header, rows)
TableData = Tuple[List[str], List[list]]

PRETTY_DIGITS = 4


def sequence_labels(ensemble: Ensemble) -> List[str]:
    """
    Labels of the sequences in the order of the per-sequence scores.

    These are the sequence IDs. If the IDs are not unique, the sequences are
    sorted by content instead and labelled with their position (0, 1, ...).
    """
    ids = [record.id for record in ensemble.dataset.records]
    if len(set(ids)) == len(ids):
        return ids
    return [str(i) for i in range(len(ids))]


def heuristic_table(scores, out_format: str, ensemble: Ensemble) -> TableData:
    """
    Turn the output of a heuristic score into a header and labelled rows.

    - "flat": one row per pair of alignments (`alignment_x`, `alignment_y`, `distance`).
    - "matrix": one row and one column per alignment.
    - "sequence": one row per sequence (`sequence`, `score`).
    - "residue": one row per residue (`sequence`, `position`, `score`), positions start at 1.
    """
    names = ensemble.names
    if out_format == "flat":
        header = ["alignment_x", "alignment_y", "distance"]
        pairs = itertools.combinations(names, 2)
        rows = [[x, y, dist] for (x, y), dist in zip(pairs, scores)]
    elif out_format == "matrix":
        header = ["alignment", *names]
        rows = [[name, *row] for name, row in zip(names, scores)]
    elif out_format == "sequence":
        header = ["sequence", "score"]
        rows = [[seq, score] for seq, score in zip(sequence_labels(ensemble), scores)]
    elif out_format == "residue":
        header = ["sequence", "position", "score"]
        rows = [
            [seq, position, score]
            for seq, residues in zip(sequence_labels(ensemble), scores)
            for position, score in enumerate(residues, start=1)
        ]
    else:
        raise ValueError(f"No table layout for output format '{out_format}'")
    return header, rows


def write_table(table: TableData, stream: TextIO) -> None:
    """Write CSV, or a rounded table if `stream` is a terminal."""
    if stream.isatty():
        write_pretty(table, stream)
    else:
        write_csv(table, stream)


def write_csv(table: TableData, stream: TextIO) -> None:
    """Write the table as CSV with full float precision."""
    header, rows = table
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)


def write_pretty(table: TableData, stream: TextIO) -> None:
    """Write the table with rich, floats rounded to PRETTY_DIGITS digits."""
    from rich import box
    from rich.console import Console
    from rich.table import Table

    header, rows = table
    numeric = [not isinstance(value, str) for value in rows[0]] if rows else []
    pretty = Table(box=box.SIMPLE_HEAD)
    for i, (name, is_numeric) in enumerate(
        itertools.zip_longest(header, numeric, fillvalue=False)
    ):
        # Label columns keep their full width, so file names and sequence IDs
        # stay on one line. In a narrow terminal, rich shrinks the number
        # columns instead and wraps their headers ("fold" instead of "…").
        label_width = None if is_numeric else max(len(str(row[i])) for row in rows)
        pretty.add_column(
            name,
            justify="right" if is_numeric else "left",
            overflow="fold",
            min_width=label_width,
        )
    for row in rows:
        pretty.add_row(*(_pretty_value(value) for value in row))
    Console(file=stream, highlight=False).print(pretty)


def _pretty_value(value) -> str:
    if isinstance(value, (str, int)):
        return str(value)
    return f"{float(value):.{PRETTY_DIGITS}f}"
