"""Загрузка коллекции из папки или ZIP-архива (без распаковки на диск)."""
import zipfile
from pathlib import Path
from typing import Dict

TEXT_EXT = {".txt", ".md", ".text", ".rst", ".csv", ".log"}


def _decode(raw: bytes) -> str:
    for enc in ("utf-8-sig", "cp1251"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")   # неизвестная кодировка: без падения


def load_from_folder(folder: str) -> Dict[str, str]:
    root = Path(folder)
    docs = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in TEXT_EXT:
            try:
                docs[p.relative_to(root).as_posix()] = _decode(p.read_bytes())
            except OSError:
                pass
    return docs


def load_from_zip(path: str) -> Dict[str, str]:
    docs = {}
    with zipfile.ZipFile(path) as zf:
        for info in sorted(zf.infolist(), key=lambda i: i.filename):
            if info.is_dir() or Path(info.filename).suffix.lower() not in TEXT_EXT:
                continue
            docs[info.filename] = _decode(zf.read(info))
    return docs


def load_documents(source: str) -> Dict[str, str]:
    p = Path(source)
    if p.is_dir():
        return load_from_folder(source)
    if p.is_file() and p.suffix.lower() == ".zip":
        return load_from_zip(source)
    raise ValueError(f"Источник должен быть папкой или .zip: {source}")


def source_signature(source: str):
    """Дешёвый отпечаток источника (пути, размеры, mtime) для проверки кэша."""
    p = Path(source)
    if p.is_dir():
        items = tuple((q.relative_to(p).as_posix(), q.stat().st_size, q.stat().st_mtime_ns)
                      for q in sorted(p.rglob("*"))
                      if q.is_file() and q.suffix.lower() in TEXT_EXT)
    else:
        st = p.stat()
        items = (st.st_size, st.st_mtime_ns)
    return (str(p.resolve()), items)
