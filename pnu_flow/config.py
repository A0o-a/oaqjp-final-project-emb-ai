"""
Citations (open-source):
- NumPy: https://numpy.org/
- Pandas: https://pandas.pydata.org/
- SimPy: https://simpy.readthedocs.io/
- PyTorch: https://pytorch.org/
- NetworkX: https://networkx.org/
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class PathsConfig:
    root_dir: Path = Path(__file__).resolve().parent
    artifacts_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent / "artifacts")
    models_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent / "artifacts" / "models")
    scalers_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent / "artifacts" / "scalers")
    data_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent / "artifacts" / "data")


@dataclass
class SimulationConfig:
    seed: int = 42
    days: List[str] = field(default_factory=lambda: ["Sun", "Mon", "Tue", "Wed", "Thu"])
    building_zones: List[str] = field(
        default_factory=lambda: [
            "main_entrance",
            "corridor_A_G",
            "corridor_B_G",
            "elevator_lobby_G",
            "cafeteria",
            "stairs_G1",
            "elevator_lobby_1",
            "corridor_A_1",
            "corridor_B_1",
            "study_hall_1",
            "stairs_12",
            "elevator_lobby_2",
            "corridor_A_2",
            "corridor_B_2",
            "lecture_hall_201",
        ]
    )
    zone_capacity: dict = field(
        default_factory=lambda: {
            "main_entrance": 120,
            "corridor_A_G": 180,
            "corridor_B_G": 150,
            "elevator_lobby_G": 100,
            "cafeteria": 220,
            "stairs_G1": 80,
            "elevator_lobby_1": 90,
            "corridor_A_1": 160,
            "corridor_B_1": 140,
            "study_hall_1": 120,
            "stairs_12": 70,
            "elevator_lobby_2": 80,
            "corridor_A_2": 150,
            "corridor_B_2": 120,
            "lecture_hall_201": 200,
        }
    )
    simulation_interval_minutes: int = 5
    operating_hours: tuple = (7, 20)


@dataclass
class ModelConfig:
    lookback_steps: int = 4
    forecast_horizon: int = 3
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.2
    learning_rate: float = 1e-3
    batch_size: int = 64
    epochs: int = 12
    confidence_threshold: float = 0.60
    penalty_factor: float = 1.2


@dataclass
class EvaluationConfig:
    mae_acceptance_threshold: float = 0.10


PATHS = PathsConfig()
SIM_CFG = SimulationConfig()
MODEL_CFG = ModelConfig()
EVAL_CFG = EvaluationConfig()


def ensure_directories() -> None:
    for d in [PATHS.artifacts_dir, PATHS.models_dir, PATHS.scalers_dir, PATHS.data_dir]:
        d.mkdir(parents=True, exist_ok=True)
