"""Where the corpus lives.

The same code runs in three places: a Kaggle notebook (extracted under
/kaggle/input), a local machine with an extracted folder, or a local machine
with only Datasets.zip. `DataSource.auto()` picks whichever is present, so no
path handling leaks into the adapters.
"""
from __future__ import annotations

import fnmatch
import io
import os
import zipfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional


class DataSource(ABC):
    """Read-only access to corpus files by posix-style relative path.

    Paths are always relative to the directory *containing* `Datasets/`, e.g.
    "Datasets/HUST/1-1/data.parquet".
    """

    @abstractmethod
    def glob(self, pattern: str) -> list[str]:
        """Return sorted paths matching a glob pattern."""

    @abstractmethod
    def read_bytes(self, path: str) -> bytes:
        """Return the raw bytes of one file."""

    def open(self, path: str) -> io.BytesIO:
        return io.BytesIO(self.read_bytes(path))

    @abstractmethod
    def exists(self, path: str) -> bool: ...

    @staticmethod
    def auto(hint: str | os.PathLike | None = None) -> "DataSource":
        """Find the corpus without being told where it is.

        Order: explicit hint, Kaggle input mounts, ./Datasets, ./Datasets.zip.
        """
        if hint is not None:
            p = Path(hint)
            if p.is_dir():
                return DirectorySource(p if p.name != "Datasets" else p.parent)
            if p.is_file() and p.suffix == ".zip":
                return ZipSource(p)
            raise FileNotFoundError(f"no corpus at {hint}")

        found = find_corpus_root(Path("/kaggle/input"))
        if found is not None:
            return DirectorySource(found)

        for base in (Path.cwd(), Path(__file__).resolve().parents[2]):
            if (base / "Datasets").is_dir():
                return DirectorySource(base)
            if (base / "Datasets.zip").is_file():
                return ZipSource(base / "Datasets.zip")

        raise FileNotFoundError(
            "Corpus not found. Attach the Kaggle dataset, or pass an explicit "
            "path: DataSource.auto('/path/to/Datasets.zip')"
        )


def find_corpus_root(base: str | os.PathLike, max_depth: int = 4) -> Optional[Path]:
    """First folder at most ``max_depth`` levels below ``base`` that contains a
    ``Datasets`` folder (Kaggle mounts datasets at /kaggle/input/<slug> or, in newer
    layouts, at /kaggle/input/datasets/<owner>/<slug>)."""
    base = Path(base)
    if not base.is_dir():
        return None
    level = [base]
    for _ in range(max_depth + 1):
        for d in level:   # exact name: macOS file systems ignore case
            if any(c.name == "Datasets" and c.is_dir() for c in d.iterdir()):
                return d
        level = sorted(c for d in level for c in d.iterdir() if c.is_dir() and c.name != "Datasets")
        if not level:
            break
    return None


class DirectorySource(DataSource):
    """An extracted corpus on disk. This is the Kaggle case."""

    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)
        if not (self.root / "Datasets").is_dir():
            raise FileNotFoundError(f"no Datasets/ under {self.root}")

    def glob(self, pattern: str) -> list[str]:
        return sorted(
            p.relative_to(self.root).as_posix() for p in self.root.glob(pattern)
        )

    def read_bytes(self, path: str) -> bytes:
        return (self.root / path).read_bytes()

    def exists(self, path: str) -> bool:
        return (self.root / path).exists()

    def __repr__(self) -> str:
        return f"DirectorySource({self.root})"


class ZipSource(DataSource):
    """The corpus still inside Datasets.zip.

    Random access to a single member is cheap once the central directory is
    read, so this is a practical way to work locally without unpacking 46.83 GB.
    """

    def __init__(self, zip_path: str | os.PathLike):
        self.zip_path = Path(zip_path)
        self._zf = zipfile.ZipFile(self.zip_path)
        self._names = [n for n in self._zf.namelist() if not n.endswith("/")]

    def glob(self, pattern: str) -> list[str]:
        return sorted(n for n in self._names if fnmatch.fnmatch(n, pattern))

    def read_bytes(self, path: str) -> bytes:
        return self._zf.read(path)

    def exists(self, path: str) -> bool:
        try:
            self._zf.getinfo(path)
            return True
        except KeyError:
            return False

    def __repr__(self) -> str:
        return f"ZipSource({self.zip_path})"
