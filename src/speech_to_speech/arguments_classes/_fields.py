from dataclasses import field
from typing import TypeVar

T = TypeVar("T")


def option(default: T, help_text: str) -> T:
    """Declare an argument with a default and public CLI help."""
    return field(default=default, metadata={"help": help_text})
