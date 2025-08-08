import csv
from dataclasses import dataclass, astuple
from pathlib import Path
from typing import Optional, Self, Sequence


@dataclass(frozen=True)
class Key:
    benchmark: str
    device: str
    optimizer: str
    iteration: int

    @classmethod
    def from_sequence(cls, row: Sequence[str]) -> Self:
        assert len(row) == 4
        return cls(row[0], row[1], row[2], int(row[3]))


@dataclass(frozen=True)
class Entry:
    file: str
    time: float
    gates: int
    weighted: float
    depth: Optional[int]
    fidelity: Optional[float]

    @classmethod
    def from_sequence(cls, row: Sequence[str]) -> Self:
        assert len(row) == 6
        file = row[0]
        time = float(row[1])
        gates = int(row[2])
        weighted = float(row[3])
        try:
            depth = int(row[4])
        except ValueError:
            depth = None
        try:
            fidelity = float(row[5])
        except ValueError:
            fidelity = None
        return cls(file, time, gates, weighted, depth, fidelity)


@dataclass(frozen=True)
class Database:
    file: Path

    def get(
        self, benchmark: str, device: str, optimizer: str, iteration: int
    ) -> Optional[Entry]:
        if not self.file.exists():
            return None
        with open(self.file, "r") as f:
            reader = csv.reader(f)
            for row in reader:
                key, entry = _parse_row(row)
                if key == Key(benchmark, device, optimizer, iteration):
                    return entry
        return None

    def __setitem__(self, key: tuple[str, str, str, int], value: Entry) -> None:
        try:
            with open(self.file) as f:
                items = dict(_parse_row(row) for row in csv.reader(f))
        except FileNotFoundError:
            items = {}
        items[Key.from_sequence(key)] = value
        with open(self.file, "w") as f:
            csv.writer(f).writerows(astuple(k) + astuple(v) for k, v in items.items())


def _parse_row(row: list[str]) -> tuple[Key, Entry]:
    assert len(row) == 10
    return Key.from_sequence(row[:4]), Entry.from_sequence(row[4:])
