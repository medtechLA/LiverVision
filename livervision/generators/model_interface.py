"""Generator adapter contract."""
from __future__ import annotations
from abc import ABC, abstractmethod
from pathlib import Path

class GeneratorAdapter(ABC):
    name: str

    @abstractmethod
    def train(self, fold_data, run_config, run_dir) -> Path:
        pass

    @abstractmethod
    def generate(self, cond, run_config):
        pass

    @abstractmethod
    def load(self, ckpt, run_config=None):
        pass
