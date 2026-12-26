"""Command line entry point: train, evaluate, check."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .data import load
from .evaluate import cross_validate
from .model import NaiveBayes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sms-spam", description="Naive Bayes SMS spam filter.")
    parser.add_argument("--data", type=Path, default=Path("data/sms.tsv"), help="dataset, fetched if missing")
    parser.add_argument("--model", type=Path, default=Path("data/model.json"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train", help="train on the full dataset and save the model")
    commands.add_parser("evaluate", help="5-fold cross-validation")
    check = commands.add_parser("check", help="classify a message, exit code 1 for spam")
    check.add_argument("message")
    args = parser.parse_args(argv)

    if args.command == "evaluate":
        print(json.dumps(cross_validate(load(args.data)), indent=2))
        return 0
    if args.command == "train":
        NaiveBayes().fit(load(args.data)).save(args.model)
        print(f"saved {args.model}")
        return 0
    if not args.model.exists():
        print("error: no model yet, run 'train' first", file=sys.stderr)
        return 2
    model = NaiveBayes.load(args.model)
    probability = model.spam_probability(args.message)
    print(f"{'SPAM' if probability >= 0.9 else 'ok'}  {probability:.3f}")
    for token, weight in model.explain(args.message):
        print(f"  {weight:+.2f}  {token}")
    return int(probability >= 0.9)
