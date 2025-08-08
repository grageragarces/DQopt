import sqlite3 as sqlite3
from contextlib import contextmanager, closing
from dataclasses import dataclass
from enum import StrEnum, auto
from pathlib import Path
from sqlite3 import Cursor
from typing import Type, Iterator


def main():
    with Database(Path.cwd().parent / "benchmark.db").connect() as cur:
        create_tables(cur)


@dataclass(frozen=True)
class Database:
    file: Path

    @contextmanager
    def connect(self) -> Iterator[Cursor]:
        with closing(sqlite3.connect(self.file)) as con:
            with closing(con.cursor()) as cur:
                create_tables(cur)
                yield cur
            con.commit()


def create_tables(cur: Cursor):
    cur.execute("PRAGMA foreign_keys = ON")
    _create_enum(cur, Abstraction, "abstraction")
    _create_enum(cur, Platform, "platform")
    _create_enum(cur, JobStatus, "status")

    cur.execute(
        "CREATE TABLE IF NOT EXISTS benchmark"
        "(id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE ON CONFLICT IGNORE)"
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS original (
            id INTEGER PRIMARY KEY,
            filename TEXT NOT NULL UNIQUE ON CONFLICT IGNORE,
            benchmark INTEGER NOT NULL REFERENCES benchmark,
            abstraction INTEGER NOT NULL REFERENCES abstraction,
            size INTEGER NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS backend (
            id INTEGER PRIMARY KEY,
            platform INTEGER NOT NULL REFERENCES platform,
            name TEXT NOT NULL
        )
        """
    )

    cur.execute(
        """
            CREATE TABLE IF NOT EXISTS tket (
                id INTEGER PRIMARY KEY,
                time text NOT NULL DEFAULT (datetime()),
                backend INTEGER NOT NULL REFERENCES backend,
                info TEXT NOT NULL
            )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS device (
            id INTEGER PRIMARY KEY,
            backend INTEGER NOT NULL REFERENCES backend,
            tket INTEGER NOT NULL REFERENCES tket,
            time TEXT NOT NULL DEFAULT (datetime())
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS preprocess (
            id INTEGER PRIMARY KEY,
            filename TEXT NOT NULL UNIQUE,
            original INTEGER NOT NULL REFERENCES original,
            device INTEGER NOT NULL REFERENCES device,
            size INTEGER NOT NULL,
            count INTEGER NOT NULL, 
            aq INTEGER NOT NULL
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS simulate (
            circuit INTEGER NOT NULL REFERENCES preprocess,
            fidelity REAL NOT NULL,
            pass INTEGER NOT NULL
        )
        """
    )

    cur.execute("SELECT id FROM status WHERE name = ?", [JobStatus.PENDING])
    (pending,) = cur.fetchone()
    assert isinstance(pending, int)
    cur.execute(
        f"""
        CREATE TABLE IF NOT EXISTS job (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL UNIQUE,
            backend INTEGER NOT NULL REFERENCES backend,
            simulation INTEGER NOT NULL,
            batch INTEGER NOT NULL,
            status INTEGER NOT NULL DEFAULT {pending} REFERENCES status
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS optimizer (
            id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE ON CONFLICT IGNORE
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS gpu (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            memory INTEGER NOT NULL,
            count INTEGER NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS classical (
            id INTEGER PRIMARY KEY,
            os TEXT NOT NULL,
            node TEXT NOT NULL,
            arch TEXT NOT NULL,
            cores INTEGER NOT NULL,
            freq REAL NOT NULL,
            memory INTEGER NOT NULL,
            gpu INTEGER REFERENCES gpu,
            time TEXT NOT NULL DEFAULT (datetime())
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS compilation (
            id INTEGER PRIMARY KEY,
            classical INTEGER NOT NULL REFERENCES classical,
            device INTEGER NOT NULL REFERENCES device,
            optimizer INTEGER NOT NULL REFERENCES optimizer,
            original INTEGER NOT NULL REFERENCES preprocess,
            result TEXT NOT NULL UNIQUE,
            time REAL NOT NULL,
            count INTEGER NOT NULL,
            weighted REAL NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS qiskit_config (
            id INTEGER PRIMARY KEY REFERENCES compilation,
            tolerance REAL NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS tket_config (
            id INTEGER PRIMARY KEY REFERENCES compilation,
            level INTEGER NOT NULL,
            custom INTEGER NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS bqskit_config (
            id INTEGER PRIMARY KEY REFERENCES compilation,
            level INTEGER NOT NULL,
            window INTEGER NOT NULL,
            tolerance REAL NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS cognac_config (
            id INTEGER PRIMARY KEY REFERENCES compilation,
            window INTEGER NOT NULL,
            batch INTEGER NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS combined_config (
            id INTEGER PRIMARY KEY REFERENCES compilation,
            window INTEGER NOT NULL,
            cognac_first INTEGER NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS experiment (
            id INTEGER PRIMARY KEY,
            job INTEGER NOT NULL REFERENCES job,
            offset INTEGER NOT NULL,
            pid INTEGER NOT NULL REFERENCES preprocess,
            compiled INTEGER REFERENCES compilation,
            submitted TEXT,
            UNIQUE (job, offset),
            UNIQUE (job, pid, compiled)
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS result (
            id INTEGER PRIMARY KEY REFERENCES job,
            data TEXT NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS analysis (
            id INTEGER PRIMARY KEY REFERENCES experiment,
            fidelity REAL NOT NULL
        )
        """
    )


class Abstraction(StrEnum):
    INDEP = auto()
    MAPPED = auto()
    PREPROCESSED = auto()


class Platform(StrEnum):
    IBM = auto()
    IONQ = auto()


class JobStatus(StrEnum):
    PENDING = auto()
    SUCCESS = auto()
    FAILURE = auto()


def _create_enum(cur: Cursor, enum: Type[StrEnum], name: str):
    cur.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {name} (
            id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE ON CONFLICT IGNORE
        )
        """
    )
    cur.executemany(f"INSERT INTO {name}(name) VALUES (?)", ([value] for value in enum))


if __name__ == "__main__":
    main()
