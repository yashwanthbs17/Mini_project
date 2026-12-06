"""SQLite storage: projects (+cached embeddings), submission log, settings."""
import hashlib
import sqlite3
from contextlib import contextmanager

import pandas as pd

from .config import DB_PATH, DEFAULTS, SEED_CSV

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    abstract TEXT DEFAULT '',
    academic_year TEXT DEFAULT '',
    source TEXT DEFAULT 'seed',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    emb BLOB, emb_model TEXT, emb_hash TEXT
);
CREATE TABLE IF NOT EXISTS submissions(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT DEFAULT CURRENT_TIMESTAMP,
    title TEXT, abstract TEXT,
    alpha REAL, review REAL, similar REAL,
    best_score REAL, verdict TEXT,
    best_match_id INTEGER, best_match_title TEXT,
    mode TEXT, decision TEXT, note TEXT
);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
"""


@contextmanager
def connect(db_path=DB_PATH):
    con = sqlite3.connect(str(db_path), timeout=30)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    finally:
        con.close()


def text_hash(text: str, model: str) -> str:
    return hashlib.sha1(f"{model}|{text}".encode("utf-8")).hexdigest()


def init_db(db_path=DB_PATH, seed_csv=SEED_CSV):
    db_path.parent.mkdir(parents=True, exist_ok=True) if hasattr(db_path, "parent") else None
    with connect(db_path) as con:
        con.executescript(SCHEMA)
        n = con.execute("SELECT COUNT(*) FROM projects").fetchone()[0]
    if n == 0 and seed_csv is not None and str(seed_csv) and _exists(seed_csv):
        df = pd.read_csv(seed_csv)
        add_projects(df, source="seed", db_path=db_path)


def _exists(p) -> bool:
    from pathlib import Path
    return Path(p).exists()


# ---------- projects ----------
def load_projects(db_path=DB_PATH) -> pd.DataFrame:
    with connect(db_path) as con:
        return pd.read_sql_query(
            "SELECT id, title, abstract, academic_year, source, created_at, emb, emb_model, emb_hash "
            "FROM projects ORDER BY id", con)


def add_project(title, abstract="", academic_year="", source="user", db_path=DB_PATH) -> int:
    with connect(db_path) as con:
        cur = con.execute(
            "INSERT INTO projects(title, abstract, academic_year, source) VALUES (?,?,?,?)",
            (title.strip(), (abstract or "").strip(), (academic_year or "").strip(), source))
        return cur.lastrowid


def add_projects(df: pd.DataFrame, source="import", db_path=DB_PATH) -> int:
    """Insert rows from a DataFrame with a `title` column (optional academic_year, abstract)."""
    rows = []
    for _, r in df.iterrows():
        t = str(r.get("title", "") or "").strip()
        if t and t.lower() != "nan":
            rows.append((t, str(r.get("abstract", "") or "").replace("nan", "").strip(),
                         str(r.get("academic_year", "") or "").replace("nan", "").strip(), source))
    with connect(db_path) as con:
        con.executemany("INSERT INTO projects(title, abstract, academic_year, source) VALUES (?,?,?,?)", rows)
    return len(rows)


def delete_project(project_id: int, db_path=DB_PATH):
    with connect(db_path) as con:
        con.execute("DELETE FROM projects WHERE id=?", (int(project_id),))


def save_embeddings(db_path, updates):
    """updates: list of (id, bytes, model, hash)."""
    with connect(db_path) as con:
        con.executemany("UPDATE projects SET emb=?, emb_model=?, emb_hash=? WHERE id=?",
                        [(b, m, h, i) for i, b, m, h in updates])


# ---------- settings ----------
def get_settings(db_path=DB_PATH) -> dict:
    cfg = dict(DEFAULTS)
    with connect(db_path) as con:
        for r in con.execute("SELECT key, value FROM settings"):
            try:
                cfg[r["key"]] = float(r["value"])
            except ValueError:
                pass
    return cfg


def set_settings(alpha, review, similar, db_path=DB_PATH):
    with connect(db_path) as con:
        con.executemany("INSERT INTO settings(key, value) VALUES (?,?) "
                        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                        [("alpha", str(alpha)), ("review", str(review)), ("similar", str(similar))])


# ---------- submissions ----------
def log_submission(res, db_path=DB_PATH) -> int:
    best = res.matches[0] if res.matches else None
    with connect(db_path) as con:
        cur = con.execute(
            "INSERT INTO submissions(title, abstract, alpha, review, similar, best_score, verdict, "
            "best_match_id, best_match_title, mode) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (res.title, res.abstract, res.alpha, res.review, res.similar, float(res.best_score),
             res.verdict, best.id if best else None, best.title if best else None, res.mode))
        return cur.lastrowid


def update_decision(submission_id, decision, note="", db_path=DB_PATH):
    with connect(db_path) as con:
        con.execute("UPDATE submissions SET decision=?, note=? WHERE id=?",
                    (decision, note, int(submission_id)))


def list_submissions(db_path=DB_PATH) -> pd.DataFrame:
    with connect(db_path) as con:
        return pd.read_sql_query("SELECT * FROM submissions ORDER BY id DESC", con)
