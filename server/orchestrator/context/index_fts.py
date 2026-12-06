"""SQLite FTS5 index of code chunks plus the tree-sitter symbol tables (PLAN §5.2 step 1).

One database per project, under runtime/index/. `update()` is incremental: a file is re-read
only when its modification time or size changed. Chunks follow definitions (a function, a class
header, each method of a big class); code between definitions goes into fixed-size windows.

Chunk text is not returned from the index: callers read the current file from disk by line
range, so what the model sees is never stale.
"""

from __future__ import annotations

import os
import re
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from orchestrator.context.symbols_treesitter import FileSymbols, Symbol, extract, language_of

SCHEMA_VERSION = 2
MAX_FILE_BYTES = 512 * 1024      # bigger files are usually generated or data
WINDOW_LINES = 50                # code outside definitions is indexed in windows of this size
BIG_CLASS_LINES = 80             # bigger classes are split into a header chunk and methods
BIG_DEF_LINES = 150              # bigger functions are split into windows (same symbol)

SKIP_EXT = frozenset("""
.png .jpg .jpeg .gif .bmp .ico .webp .svg .pdf .zip .gz .tgz .bz2 .xz .7z .rar .tar .whl .egg
.exe .dll .so .dylib .a .lib .o .obj .pyc .pyo .pyd .class .jar .war .bin .dat .db .sqlite
.sqlite3 .gguf .safetensors .pt .pth .onnx .npy .npz .pkl .parquet .feather .mp3 .mp4 .wav
.ogg .flac .avi .mov .mkv .ttf .otf .woff .woff2 .eot .lock .min.js .map .ipynb
""".split())

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CAMEL_PARTS = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
_HAS_CAMEL = re.compile(r"[a-z0-9][A-Z]|[A-Z]{2}[a-z]")


@dataclass
class Hit:
    path: str
    start: int           # 1-based, inclusive
    end: int
    symbol: str
    kind: str            # function | class | method | code
    score: float         # higher is better


@dataclass
class SymbolRow:
    path: str
    name: str
    kind: str
    line: int
    end_line: int
    parent: str
    signature: str

    @property
    def qualname(self) -> str:
        return f"{self.parent}.{self.name}" if self.parent else self.name


@dataclass
class UpdateStats:
    files: int = 0          # files on disk that are indexed
    indexed: int = 0        # (re)read this time
    removed: int = 0
    chunks: int = 0         # chunks written this time
    lines: int = 0          # lines read this time
    seconds: float = 0.0


def split_identifier(name: str) -> list[str]:
    """'fit_budget' -> ['fit', 'budget']; 'MockTransport' -> ['mock', 'transport']."""
    parts = []
    for piece in name.split("_"):
        if piece:
            parts.extend(p.lower() for p in (_CAMEL_PARTS.findall(piece) or [piece]))
    return parts


def camel_words(text: str) -> str:
    """The parts of camelCase identifiers in text. unicode61 already splits snake_case on '_',
    but keeps 'MockTransport' as one token; this column lets 'transport' find it."""
    seen: set[str] = set()
    for ident in set(_IDENT.findall(text)):
        if _HAS_CAMEL.search(ident):
            seen.update(split_identifier(ident))
    return " ".join(sorted(seen))


def fts_query(terms: Iterable[str]) -> str | None:
    """An FTS5 MATCH expression: each term is a phrase of its identifier parts, ORed."""
    phrases = []
    for t in terms:
        parts = [p for p in split_identifier(t) if p]
        if not parts:
            continue
        phrase = '"' + " ".join(parts).replace('"', "") + '"'
        if phrase not in phrases:
            phrases.append(phrase)
    return " OR ".join(phrases[:32]) if phrases else None


def make_chunks(n_lines: int, defs: list[Symbol], lines: list[str]) -> list[tuple[int, int, str, str]]:
    """(start, end, symbol, kind) chunks covering the file's non-blank code."""
    units: list[tuple[int, int, str, str]] = []
    top = [d for d in defs if not d.parent and d.kind in ("function", "class")]
    for d in top:
        size = d.end_line - d.line + 1
        if d.kind == "class" and size > BIG_CLASS_LINES:
            methods = sorted((m for m in defs if m.parent == d.name and m.kind == "method"
                              and d.line <= m.line <= d.end_line), key=lambda m: m.line)
            header_end = methods[0].line - 1 if methods else d.end_line
            units.append((d.line, max(d.line, header_end), d.name, "class"))
            for m in methods:
                units.extend(_split(m.line, m.end_line, f"{d.name}.{m.name}", "method"))
        else:
            units.extend(_split(d.line, d.end_line, d.name, d.kind))
    units.sort()
    out: list[tuple[int, int, str, str]] = []
    pos = 1
    for start, end, sym, kind in units:
        if start < pos:                  # overlaps (nested containers): keep the first
            continue
        out.extend(_gap_windows(pos, start - 1, lines))
        out.append((start, end, sym, kind))
        pos = end + 1
    out.extend(_gap_windows(pos, n_lines, lines))
    return out


def _split(start: int, end: int, sym: str, kind: str) -> list[tuple[int, int, str, str]]:
    if end - start + 1 <= BIG_DEF_LINES:
        return [(start, end, sym, kind)]
    return [(s, min(end, s + WINDOW_LINES - 1), sym, kind) for s in range(start, end + 1, WINDOW_LINES)]


def _gap_windows(start: int, end: int, lines: list[str]) -> list[tuple[int, int, str, str]]:
    out = []
    s = start
    while s <= end:
        e = min(end, s + WINDOW_LINES - 1)
        if any(lines[i - 1].strip() for i in range(s, e + 1)):
            out.append((s, e, "", "code"))
        s = e + 1
    return out


class CodeIndex:
    def __init__(self, root: Path, db_path: Path, ignored: Callable[[str], bool] = lambda p: False):
        self.root = Path(root).resolve()
        self.db_path = Path(db_path)
        self.ignored = ignored
        self.lock = threading.RLock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.db_path, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self._schema()
        self.last_update: float = 0.0

    # ---------------------------------------------------------------- schema

    def _schema(self) -> None:
        version = self.db.execute("PRAGMA user_version").fetchone()[0]
        if version != SCHEMA_VERSION:
            for t in ("files", "chunks", "fts", "symbols", "refs", "imports"):
                self.db.execute(f"DROP TABLE IF EXISTS {t}")
        self.db.executescript(f"""
            CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, mtime_ns INTEGER,
                size INTEGER, lang TEXT, lines INTEGER);
            CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, path TEXT, start INTEGER,
                "end" INTEGER, symbol TEXT, kind TEXT);
            CREATE INDEX IF NOT EXISTS chunks_path ON chunks(path);
            CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(symbol, words, body,
                tokenize='porter unicode61');
            CREATE TABLE IF NOT EXISTS symbols(path TEXT, name TEXT, kind TEXT, line INTEGER,
                end_line INTEGER, parent TEXT, signature TEXT);
            CREATE INDEX IF NOT EXISTS symbols_name ON symbols(name);
            CREATE INDEX IF NOT EXISTS symbols_path ON symbols(path);
            CREATE TABLE IF NOT EXISTS refs(path TEXT, name TEXT, count INTEGER, lines TEXT);
            CREATE INDEX IF NOT EXISTS refs_name ON refs(name);
            CREATE INDEX IF NOT EXISTS refs_path ON refs(path);
            CREATE TABLE IF NOT EXISTS imports(path TEXT, module TEXT, name TEXT, alias TEXT,
                line INTEGER);
            CREATE INDEX IF NOT EXISTS imports_path ON imports(path);
            CREATE INDEX IF NOT EXISTS imports_name ON imports(name);
            PRAGMA user_version={SCHEMA_VERSION};
        """)
        self.db.commit()

    def close(self) -> None:
        with self.lock:
            self.db.close()

    # ---------------------------------------------------------------- scanning

    def scan(self) -> dict[str, tuple[int, int]]:
        """{relative path: (mtime_ns, size)} for the files that should be indexed."""
        out: dict[str, tuple[int, int]] = {}
        stack = [""]
        while stack:
            rel_dir = stack.pop()
            try:
                entries = list(os.scandir(self.root / rel_dir if rel_dir else self.root))
            except OSError:
                continue
            for e in entries:
                rel = f"{rel_dir}/{e.name}" if rel_dir else e.name
                try:
                    if e.is_dir(follow_symlinks=False):
                        if not self.ignored(rel):
                            stack.append(rel)
                        continue
                    if not e.is_file(follow_symlinks=False) or self.ignored(rel):
                        continue
                    name = e.name.lower()
                    if any(name.endswith(x) for x in SKIP_EXT):
                        continue
                    st = e.stat()
                except OSError:
                    continue
                if st.st_size <= MAX_FILE_BYTES:
                    out[rel] = (st.st_mtime_ns, st.st_size)
        return out

    def update(self) -> UpdateStats:
        t0 = time.perf_counter()
        stats = UpdateStats()
        disk = self.scan()
        with self.lock:
            known = {p: (m, s) for p, m, s in self.db.execute("SELECT path, mtime_ns, size FROM files")}
        changed = [p for p, sig in disk.items() if known.get(p) != sig]
        removed = [p for p in known if p not in disk]
        stats.files, stats.removed = len(disk), len(removed)

        prepared = []
        for path in changed:
            item = self._prepare(path, disk[path])
            if item is not None:
                prepared.append(item)
                stats.lines += item[1][4]
                stats.chunks += len(item[2])
        stats.indexed = len(prepared)

        with self.lock, self.db:
            for path in [*removed, *changed]:
                self._delete(path)
            for path, file_row, chunks, syms in prepared:
                self.db.execute("INSERT INTO files VALUES (?,?,?,?,?)", file_row)
                for start, end, symbol, kind, body, words in chunks:
                    cur = self.db.execute(
                        'INSERT INTO chunks(path, start, "end", symbol, kind) VALUES (?,?,?,?,?)',
                        (path, start, end, symbol, kind))
                    self.db.execute("INSERT INTO fts(rowid, symbol, words, body) VALUES (?,?,?,?)",
                                    (cur.lastrowid, " ".join(split_identifier(symbol)) if symbol else "",
                                     words, body))
                if syms is not None:
                    self.db.executemany("INSERT INTO symbols VALUES (?,?,?,?,?,?,?)",
                                        [(path, d.name, d.kind, d.line, d.end_line, d.parent,
                                          d.signature) for d in syms.defs])
                    self.db.executemany("INSERT INTO refs VALUES (?,?,?,?)",
                                        [(path, n, syms.ref_counts.get(n, len(ls)),
                                          ",".join(map(str, ls))) for n, ls in syms.refs.items()])
                    self.db.executemany("INSERT INTO imports VALUES (?,?,?,?,?)",
                                        [(path, i.module, i.name, i.alias, i.line) for i in syms.imports])
        self.last_update = time.monotonic()
        stats.seconds = time.perf_counter() - t0
        return stats

    def _delete(self, path: str) -> None:
        self.db.execute("DELETE FROM fts WHERE rowid IN (SELECT id FROM chunks WHERE path=?)", (path,))
        for t in ("chunks", "files", "symbols", "refs", "imports"):
            self.db.execute(f"DELETE FROM {t} WHERE path=?", (path,))

    def _prepare(self, path: str, sig: tuple[int, int]):
        """(path, files row, chunks, symbols) for one file; None if unreadable. A binary file
        gets a files row and nothing else, so it isn't read again until it changes."""
        try:
            data = (self.root / path).read_bytes()
        except OSError:
            return None
        if b"\0" in data[:8192]:
            return path, (path, sig[0], sig[1], "binary", 0), [], None
        text = data.decode("utf-8", "replace")
        lines = text.splitlines()
        lang = language_of(path)
        syms: FileSymbols | None = None
        if lang:
            try:
                syms = extract(lang, data)
            except Exception:          # a grammar bug must not stop indexing
                syms = None
        chunks = []
        for start, end, symbol, kind in make_chunks(len(lines), syms.defs if syms else [], lines):
            body = "\n".join(lines[start - 1:end])
            chunks.append((start, end, symbol, kind, body, camel_words(body)))
        return path, (path, sig[0], sig[1], lang, len(lines)), chunks, syms

    # ---------------------------------------------------------------- queries

    def search(self, terms: Iterable[str], limit: int = 20, paths: Iterable[str] | None = None) -> list[Hit]:
        q = fts_query(terms)
        if q is None:
            return []
        sql = ('SELECT c.path, c.start, c."end", c.symbol, c.kind, bm25(fts, 8.0, 2.0, 1.0) '
               "FROM fts JOIN chunks c ON c.id = fts.rowid WHERE fts MATCH ?")
        args: list = [q]
        if paths is not None:
            paths = list(paths)
            if not paths:
                return []
            sql += f" AND c.path IN ({','.join('?' * len(paths))})"
            args += paths
        sql += " ORDER BY bm25(fts, 8.0, 2.0, 1.0) LIMIT ?"
        args.append(limit)
        with self.lock:
            try:
                rows = self.db.execute(sql, args).fetchall()
            except sqlite3.OperationalError:
                return []
        return [Hit(p, s, e, sym, k, -score) for p, s, e, sym, k, score in rows]

    def definitions(self, name: str, limit: int = 20) -> list[SymbolRow]:
        """Definitions of `name`, or of `Class.method` when given a dotted name."""
        parent = ""
        if "." in name:
            parent, name = name.rsplit(".", 1)
            parent = parent.rsplit(".", 1)[-1]
        sql = "SELECT path, name, kind, line, end_line, parent, signature FROM symbols WHERE name=?"
        args: list = [name]
        if parent:
            sql += " AND parent=?"
            args.append(parent)
        sql += " ORDER BY (kind='variable'), length(path) LIMIT ?"
        args.append(limit)
        with self.lock:
            return [SymbolRow(*r) for r in self.db.execute(sql, args)]

    def symbols_in(self, path: str) -> list[SymbolRow]:
        with self.lock:
            return [SymbolRow(*r) for r in self.db.execute(
                "SELECT path, name, kind, line, end_line, parent, signature FROM symbols "
                "WHERE path=? ORDER BY line", (path,))]

    def references(self, name: str, limit: int = 30) -> list[tuple[str, int, list[int]]]:
        """(path, count, first lines) of files that use the identifier `name`."""
        with self.lock:
            rows = self.db.execute("SELECT path, count, lines FROM refs WHERE name=? "
                                   "ORDER BY count DESC, path LIMIT ?", (name, limit)).fetchall()
        return [(p, c, [int(x) for x in ls.split(",") if x]) for p, c, ls in rows]

    def imports_of(self, path: str) -> list[tuple[str, str, str]]:
        """(module, name, alias) imported by a file."""
        with self.lock:
            return self.db.execute("SELECT module, name, alias FROM imports WHERE path=?",
                                   (path,)).fetchall()

    def known_names(self, names: Iterable[str]) -> set[str]:
        """The subset of `names` that some file defines."""
        names = list(dict.fromkeys(names))
        if not names:
            return set()
        out: set[str] = set()
        with self.lock:
            for i in range(0, len(names), 500):
                part = names[i:i + 500]
                out.update(r[0] for r in self.db.execute(
                    f"SELECT DISTINCT name FROM symbols WHERE name IN ({','.join('?' * len(part))})", part))
        return out

    def files(self) -> list[str]:
        with self.lock:
            return [r[0] for r in self.db.execute("SELECT path FROM files WHERE lang != 'binary' ORDER BY path")]

    def file_info(self, path: str) -> tuple[str, int] | None:
        """(language, line count) of an indexed file."""
        with self.lock:
            row = self.db.execute("SELECT lang, lines FROM files WHERE path=?", (path,)).fetchone()
        return (row[0], row[1]) if row else None

    def has_file(self, path: str) -> bool:
        return self.file_info(path) is not None

    def resolve_path(self, text: str) -> str | None:
        """An indexed path from what a user or model wrote: a relative path, an absolute path
        inside the root, or a unique suffix ('llm.py' -> 'orchestrator/llm.py')."""
        p = text.strip().strip("`'\"").replace("\\", "/")
        if p.lower().startswith("file://"):
            p = p[7:].lstrip("/") if re.match(r"file:///[A-Za-z]:", p) else p[7:]
        try:
            ap = Path(p)
            if ap.is_absolute():
                p = ap.resolve().relative_to(self.root).as_posix()
        except (ValueError, OSError):
            return None
        p = p.removeprefix("./")
        if self.has_file(p):
            return p
        with self.lock:
            rows = self.db.execute("SELECT path FROM files WHERE path LIKE ? ESCAPE '\\' LIMIT 3",
                                   ("%/" + p.replace("%", r"\%").replace("_", r"\_"),)).fetchall()
        return rows[0][0] if len(rows) == 1 else None

    def read(self, path: str) -> str | None:
        try:
            return (self.root / path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
