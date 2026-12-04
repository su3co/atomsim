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


def palette(dark=False):
    """Colours of the animated images, for a light or a dark page, and the
    matplotlib settings that go with them."""
    c = dict(paper="#0c0e12", ink="#eceef2", ink2="#a9afbb", accent="#58c4e6", accent2="#ffa06b") if dark else dict(paper="#ffffff", ink="#16191f", ink2="#3d424d", accent="#0e6a8a", accent2="#b4531f")
    rc = {"figure.facecolor": c["paper"], "axes.facecolor": c["paper"], "savefig.facecolor": c["paper"], "axes.edgecolor": c["ink2"], "axes.labelcolor": c["ink"],
          "xtick.color": c["ink"], "ytick.color": c["ink"], "text.color": c["ink"], "legend.frameon": False, "font.size": 9}
    return c, rc
