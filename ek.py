"""Compatibility for code using the original Örgü-52K import."""
from orgu import Orgu52 as Ek, main

__all__ = ["Ek"]

if __name__ == "__main__":
    main()
