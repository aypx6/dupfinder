"""Allow running the package via `python3 -m siamese_dup`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
