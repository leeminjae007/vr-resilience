"""Command-line entry point for the VREED resilience pipeline."""

import argparse
from pathlib import Path

from .coherence import BANDS, write_cache
from .pipeline import run


def main():
    parser = argparse.ArgumentParser(prog="python -m vreed", description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action, description in [
        ("demo", "Run a small example with synthetic EEG"),
        ("cache", "Create a new coherence cache from prepared EEGLAB epochs"),
        ("run", "Analyze the VREED recordings or their coherence cache"),
    ]:
        command = commands.add_parser(action, help=description)
        if action != "demo":
            command.add_argument("--data", type=Path, required=True, help="VREED dataset root")
        command.add_argument(
            "--bands",
            nargs="+",
            choices=BANDS,
            default=("alpha", "highgamma") if action == "demo" else BANDS,
        )
        if action == "cache":
            continue
        command.add_argument("--out", type=Path, required=True, help="New results directory")
        command.add_argument(
            "--methods", nargs="+", choices=("backbone", "topk", "mst"), default=("backbone",)
        )
        command.add_argument("--seed", type=int, default=42)
        command.add_argument(
            "--density", type=float, default=0.0867, help="Top-k fraction only"
        )
        command.add_argument("--no-plots", dest="plots", action="store_false")
        if action == "run":
            command.add_argument("--cached", action="store_true", help="Use existing matrices")
            command.add_argument(
                "--legacy-blocks",
                action="store_true",
                help="Also compute the archived 19-block AUC approximation",
            )
    options = vars(parser.parse_args())
    action = options.pop("action")
    try:
        if action == "cache":
            print(write_cache(options.pop("data"), **options))
        else:
            info = run(**options)
            print(
                f"{info['source']} · {sum(info['trials'].values())} trials · {options['out']}"
            )
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
