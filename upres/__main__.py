import sys

from . import components


def main() -> int:
    if components.MANIFEST.exists():
        components.install(lambda action, done, total: print(
            f"\r{action}, {done / 1e6:.0f} of {total / 1e6:.0f} MB ", end="", file=sys.stderr))
    from .cli import main

    return main()


if __name__ == "__main__":
    raise SystemExit(main())
