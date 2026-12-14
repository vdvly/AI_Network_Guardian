from os import PathLike
from typing import Any

def dump(
    value: object,
    filename: str | PathLike[str],
    compress: int = ...,
    protocol: int | None = ...,
) -> list[str]: ...
def load(
    filename: str | PathLike[str],
    mmap_mode: str | None = ...,
    ensure_native_byte_order: str = ...,
) -> Any: ...
