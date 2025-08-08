from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ruamel.yaml import YAML

from optimizers import Optimizer


@dataclass(frozen=True)
class BenchmarkConfig:
    random: bool
    min_size: int
    skip_shor: bool
    restrict: Optional[str]

    def __contains__(self, item: str):
        if self.restrict:
            return item == self.restrict
        if self.skip_shor:
            return item != "shor"
        return True

    @classmethod
    def from_yaml(cls, config: dict):
        random = bool(config.get("random order", True))
        min_size = int(config.get("min size", 0))
        skip_shor = bool(config.get("skip shor", True))
        restrict = config.get("restrict")
        return cls(random, min_size, skip_shor, str(restrict) if restrict else None)


@dataclass(frozen=True)
class Config:
    backend: str
    benchmarks: BenchmarkConfig
    optimizers: list[Optimizer]

    @classmethod
    def from_file(cls, path: Path):
        yaml = YAML()
        with open(path) as file:
            result: dict = yaml.load(file)
        backend = str(result.get("backend", "ibm_marrakesh"))
        benchmarks = BenchmarkConfig.from_yaml(result.get("benchmarks", {}))
        optimizers = list(Optimizer.from_dict(o) for o in result.get("optimizers", []))
        return cls(backend, benchmarks, optimizers)
