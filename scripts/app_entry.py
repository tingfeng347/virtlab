"""Frozen entry point, also used by the independently launched training process."""

from multiprocessing import freeze_support

from virtlab.__main__ import main

if __name__ == "__main__":
    freeze_support()
    raise SystemExit(main())
