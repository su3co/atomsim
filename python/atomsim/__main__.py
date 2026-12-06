"""The `atomsim` command: `atomsim info`, `atomsim run STUDY.json`, `atomsim
validate`, ... (also `python -m atomsim ...`). It is the command of the Rust
crate `atomsim-cli`, carried by this package."""

import signal
import sys

from . import _core


def main():
    # Ctrl-C ends the command at once, as it ends a program: the work is in
    # Rust, and Python's own handler would wait for it to come back
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    # a reader that stops early (`atomsim --help | head`) ends it quietly, as it
    # ends a program (Python ignores SIGPIPE, and the Rust side would then stop
    # on the failed write with a traceback)
    if hasattr(signal, "SIGPIPE"):
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    sys.exit(_core.command(sys.argv[1:]))


if __name__ == "__main__":
    main()
