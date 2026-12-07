from os import PathLike

def dump(
    value: object,
    filename: str | PathLike[str],
    compress: int = ...,
    protocol: int | None = ...,
) -> list[str]: ...
