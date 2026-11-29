"""
Command line interface for the aldiscore package.

This module provides a CLI for computing alignment difficulty scores using two approaches:
1. Heuristic scoring: Computes difficulty metrics for an ensemble of alternative MSAs
   - Pairwise methods (d_SSP, d_seq, d_pos)
   - Set-based methods (conf_set, conf_entropy, conf_displace)
2. ML-based prediction: Predicts difficulty for unaligned sequences using trained models

Usage:
    Heuristic mode:
        aldiscore heuristic <in-dir> [--method] [--out-format] [--in-format]

    Prediction mode:
        aldiscore predict <in-path> --in-type {DNA,AA} [--model] [--seed] [--max-samples] [--in-format]
"""

import argparse
import contextlib
import logging
import os
import pathlib
from rich_argparse import RichHelpFormatter, RawTextRichHelpFormatter
from rich.console import Console
import shutil
from aldiscore.enums.enums import MethodEnum as ME
import sys
import traceback

console = Console()

# Available scoring modes and their corresponding methods
heuristic_modes = ["pairwise", "set-based"]
mode_map = {}
mode_map["pairwise"] = list(map(str, [ME.D_SSP, ME.D_SEQ, ME.D_POS]))
mode_map["set-based"] = list(map(str, [ME.CONF_SET, ME.CONF_ENTROPY, ME.CONF_DISPLACE]))

# Valid output formats for each scoring mode
out_format_map = {}
out_format_map["pairwise"] = [
    "scalar",
    "flat",
    "matrix",
]  # matrix: NxN distance matrix, flat: pairwise list
out_format_map["set-based"] = [
    "scalar",
    "sequence",
    "residue",
]  # sequence/residue: per-sequence/position scores


def handle_heuristic_mode(in_dir, in_format, method, out_format, verbose=False):
    """
    Process an ensemble of MSAs using heuristic scoring methods.

    Args:
        in_dir (Path): Directory containing multiple MSA files
        in_format (str): Input file format (e.g., 'fasta', 'phylip')
        method (str): Scoring method to use:
            Pairwise: 'd_ssp', 'd_seq', 'd_pos'
            Set-based: 'conf_set', 'conf_entropy', 'conf_displace'
        out_format (str): Output format:
            Pairwise: 'scalar', 'flat', 'matrix'
            Set-based: 'scalar', 'sequence', 'residue'
        verbose (bool): Show a progress bar for set-based methods.

    Returns:
        tuple: The loaded Ensemble, which labels the output, and the score(s) in the specified format.

    Raises:
        ValueError: If method or out_format is invalid for the selected mode,
            or if the directory holds fewer than 2 alignments.
    """
    for mode in heuristic_modes:
        method_valid = method in mode_map[mode]
        is_valid_format = out_format in out_format_map[mode]
        if method_valid:
            break
    if not method_valid:
        raise ValueError(f"Unknown method: {method}. Choose from {str(mode_map)}.")
    if not is_valid_format:
        raise ValueError(
            f"Invalid output format '{out_format}' for method '{method}'. "
            f"Valid formats: {', '.join(out_format_map[mode])}"
        )

    from aldiscore.datastructures.ensemble import Ensemble

    # Data type is only needed for d_phash, which is not exposed here
    ensemble = Ensemble.load(ensemble_dir=in_dir, in_format=in_format)
    if len(ensemble.alignments) < 2:
        # Every heuristic compares alignments. With a single file, all scores would be NaN.
        raise ValueError(
            f"Need at least 2 alignments in {in_dir}, found {len(ensemble.alignments)}"
        )
    return ensemble, _get_heuristic(method, out_format, verbose).compute(ensemble)


def _get_heuristic(method, out_format, verbose=False):
    """Instantiate the scoring class for a validated method name."""

    from aldiscore.scoring import pairwise, set_based

    classes = {
        ME.D_POS: pairwise.DPosDistance,
        ME.D_SSP: pairwise.SSPDistance,
        ME.D_SEQ: pairwise.DSeqDistance,
        ME.CONF_ENTROPY: set_based.ConfusionEntropy,
        ME.CONF_SET: set_based.ConfusionSet,
        ME.CONF_DISPLACE: set_based.ConfusionDisplace,
    }
    if method in mode_map["set-based"]:
        # Only the set-based scores have a progress bar (tqdm, on stderr).
        return classes[method](out_format, verbose=verbose)
    return classes[method](out_format)


@contextlib.contextmanager
def _log_to_stderr(verbose):
    """
    Send aldiscore's log records to stderr while the CLI runs, so stdout holds only the result.

    Shows warnings by default and info messages with --verbose. The handler is
    removed again on exit, so in-process calls (tests) do not stack handlers.
    """
    logger = logging.getLogger("aldiscore")
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    previous_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO if verbose else logging.WARNING)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)


def handle_predict_mode(
    in_path, in_format, in_type, max_samples, model, seed
):
    """
    Handles prediction mode for predicting alignment difficulty.

    :param in_path: Path to the sequence file.
    :param in_format: File format of the sequences.
    :param in_type: Input data type (DNA, AA).
    :param max_samples: Upper bound on number of sequence triplets.
    :param model: The model version to use for prediction.
    :param seed: The random seed for prediction.
    """
    from aldiscore.prediction.predictor import DifficultyPredictor

    predictor = DifficultyPredictor(model=model, max_samples=max_samples, seed=seed)
    return predictor.predict(
        sequences=in_path,
        in_format=in_format,
        in_type=in_type,
    )


def get_formatter_cls(cls):
    """
    Create a formatter class for argparse with custom formatting settings.

    Args:
        cls: Base formatter class (RichHelpFormatter or RawTextRichHelpFormatter)

    Returns:
        callable: Formatter factory function with custom settings

    Note:
        Uses rich library for enhanced CLI help formatting with:
        - Custom indentation for better readability
        - Dynamic width adjustment based on terminal size
    """
    formatter_class = lambda prog: cls(
        prog,
        max_help_position=40,  # indent before description starts
        width=shutil.get_terminal_size(
            (100, 20)
        ).columns,  # let it span full terminal width
    )
    return formatter_class


def main(argv=None):
    """
    Main entry point for the aldiscore CLI.

    Args:
        argv (list[str], optional): Arguments to parse instead of sys.argv[1:].
            Lets tests call the CLI in-process, so coverage can measure it.

    Exit codes:
        0: Success
        1: Error (with traceback written to stderr)
        2: Invalid arguments (raised by argparse)
    """
    parser = argparse.ArgumentParser(
        description="A command-line tool for alignment difficulty prediction and scoring.",
        formatter_class=get_formatter_cls(RichHelpFormatter),
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # Options shared by all subcommands, so they can follow the subcommand.
    common_parser = argparse.ArgumentParser(add_help=False)
    common_parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Also log info messages and show progress bars. Warnings are always shown. All of it goes to stderr.",
    )

    # Heuristic (covers pairwise + set-based)
    heuristic_parser = subparsers.add_parser(
        "heuristic",
        help="Compute alignment dispersion for an ensemble of alternative MSAs.",
        formatter_class=get_formatter_cls(RawTextRichHelpFormatter),
        parents=[common_parser],
    )
    heuristic_parser.add_argument(
        "in-dir",
        type=pathlib.Path,
        help="Path to input directory containing multiple alternative MSA files.",
    )
    heuristic_parser.add_argument(
        "--in-format",
        type=str,
        default="fasta",
        help="File format of the input sequences. Defaults to 'fasta'. Must be supported by BioPython.",
    )
    heuristic_parser.add_argument(
        "--method",
        type=str,
        default="d_pos",
        help="\n".join(
            (
                "Scoring method. Defaults to 'd_pos'.",
                f"Pairwise:  {mode_map['pairwise']}",
                f"Set-based: {mode_map['set-based']}",
            )
        ),
    )
    heuristic_parser.add_argument(
        "--out-format",
        type=str,
        default="scalar",
        help="\n".join(
            (
                "Output format. Defaults to 'scalar'.",
                f"Pairwise:  {out_format_map['pairwise']}",
                f"Set-based: {out_format_map['set-based']}",
                "Non-scalar formats print CSV, or a table if stdout is a terminal.",
            )
        ),
    )
    


    # Prediction
    predict_parser = subparsers.add_parser(
        "predict",
        help="Predict alignment dispersion for an input file of multiple sequences.",
        formatter_class=get_formatter_cls(RichHelpFormatter),
        parents=[common_parser],
    )
    predict_parser.add_argument(
        "in-path",
        type=pathlib.Path,
        help="Path to file containing multiple sequences. Gaps are always removed, so aligned input is accepted.",
    )
    predict_parser.add_argument(
        "--in-format",
        type=str,
        default="fasta",
        help="File format of the input sequences. Defaults to 'fasta'. Must be supported by BioPython.",
    )
    predict_parser.add_argument(
        "--in-type",
        type=str.upper,
        required=True,
        choices=["DNA", "AA"],
        help="Input data type, either 'DNA' or 'AA' (case-insensitive). Required.",
    )
    predict_parser.add_argument(
        "--max-samples",
        type=int,
        default=100,
        help="Upper bound on number of sequence triplets sampled for transitive consistency features. Trade-off between variance and compute. Defaults to 100.",
    )
    predict_parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Pretrained model to use, as file name without '.txt', e.g. 'v1.0_aa' or 'v1.0_dna'. Meant for development. Defaults to the latest model for the given --in-type.",
    )
    predict_parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed used for sampling in randomized features. Defaults to 0.",
    )
    args = parser.parse_args(argv)
    with _log_to_stderr(args.verbose):
        _run(args)


def _run(args):
    """Run the parsed command and write its result. Exits with 0 or 1."""
    # Output is written inside the try block, so a failure while formatting
    # also exits with 1 and a traceback instead of an uncaught exception.
    try:
        table = None
        if args.command == "heuristic":
            ensemble, out = handle_heuristic_mode(
                in_dir=getattr(args, "in-dir"),
                in_format=args.in_format,
                method=args.method,
                out_format=args.out_format,
                verbose=args.verbose,
            )
            if args.out_format != "scalar":
                from aldiscore.output import heuristic_table

                table = heuristic_table(out, args.out_format, ensemble)
        elif args.command == "predict":
            out = handle_predict_mode(
                in_path=getattr(args, "in-path"),
                in_format=args.in_format,
                in_type=args.in_type,
                max_samples=args.max_samples,
                model=args.model,
                seed=args.seed,
            )
            # The regression model can predict slightly below 0, but the
            # d_pos scores it was trained on are never negative.
            if out < 0:
                out = 0

        if table is not None:
            from aldiscore.output import write_table

            write_table(table, sys.stdout)
            sys.stdout.flush()
        else:
            sys.stdout.write(str(out))
            sys.stdout.flush()
            # The newline goes to stderr: a terminal still ends the line, and
            # stdout holds only the number for scripts that capture it.
            sys.stderr.write("\n")
    except BrokenPipeError:
        # The reader closed stdout early, e.g. `aldiscore ... | head`. Point
        # stdout at devnull so the interpreter does not fail again while
        # flushing it on exit (recipe from the Python docs on SIGPIPE).
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        sys.exit(1)
    except Exception:
        sys.stderr.write(traceback.format_exc())
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
