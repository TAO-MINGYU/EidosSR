# Modified from PySR for EidosSR.
"""CLI for running EidosSR's test suite."""

import argparse

from . import *

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "test",
        nargs="*",
        help="DEPRECATED. Use `python -m eidossr test [tests...]` instead.",
    )
