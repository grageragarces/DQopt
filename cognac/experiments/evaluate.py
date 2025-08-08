import re
import sqlite3
from collections import defaultdict
from pathlib import Path

from data import db_connect

_pattern = re.compile(r"(?P<benchmark>[a-z-0-9]+)_\w+_(?P<size>\d+)\.qasm")


def main():
    with db_connect() as cur:
        benchmarks = set(
            _pattern.fullmatch(file.name).group("benchmark")
            for file in Path("circuits").iterdir()
        )
        cur.executemany(
            "INSERT INTO benchmark(name) VALUES(?)",
            [(b,) for b in sorted(benchmarks)],
        )

        for file in Path("circuits").iterdir():
            filename = file.name
            match = _pattern.fullmatch(filename)
            benchmark, size = match.group("benchmark"), int(match.group("size"))
            cur.execute(
                "INSERT INTO circuit(filename, benchmark, size) "
                "VALUES(?, (SELECT id FROM benchmark WHERE name=?), ?)",
                (filename, benchmark, size),
            )


if __name__ == "__main__":
    main()
