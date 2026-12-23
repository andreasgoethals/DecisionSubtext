"""Compatibility entry point for running one local report."""

import argparse

from decisionsubtext import paths
from decisionsubtext.runner import run_all_notebooks


def run(name: str):
    return run_all_notebooks(only=name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=paths.EXPERIMENTS)
    run(parser.parse_args().experiment)
