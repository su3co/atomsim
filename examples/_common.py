"""Shared by the examples: the device argument and the comparison table."""

import argparse


def device():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", help="cpu, cuda:N or auto")
    return ap.parse_args().device


def table(title, rows):
    """Print `rows` of (quantity, atomsim value, reference value or None, unit)."""
    print(title)
    for name, value, ref, unit in rows:
        if ref is None:
            print(f"  {name:<46} {value:>12.5g} {unit}")
        else:
            print(f"  {name:<46} {value:>12.5g} {unit:<6} reference {ref:>12.5g}  ({100 * (value - ref) / ref:+.2f} %)")
