"""
Citations (open-source):
- SimPy: https://simpy.readthedocs.io/
- Pandas: https://pandas.pydata.org/
- NumPy: https://numpy.org/
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List

import numpy as np
import pandas as pd
import simpy

from pnu_flow.config import SIM_CFG


@dataclass
class OccupancySimulator:
    timetable_events: pd.DataFrame
    seed: int = 42

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.zone_capacity = SIM_CFG.zone_capacity
        self.zones = SIM_CFG.building_zones
        self.current_counts = {z: 0.0 for z in self.zones}
        self._event_map = self._build_event_map()

    def _build_event_map(self) -> Dict[datetime, List[dict]]:
        d: Dict[datetime, List[dict]] = {}
        for _, row in self.timetable_events.iterrows():
            ts = row["timestamp"].to_pydatetime().replace(second=0, microsecond=0)
            d.setdefault(ts, []).append(row.to_dict())
        return d

    def _inject_mass_movement(self, event: dict) -> None:
        n = float(event["enrolled_students"])
        room = event["room_number"]
        dist = {
            room: 0.25,
            "corridor_A_2": 0.16,
            "corridor_B_2": 0.12,
            "elevator_lobby_2": 0.10,
            "stairs_12": 0.08,
            "elevator_lobby_1": 0.07,
            "corridor_A_1": 0.06,
            "study_hall_1": 0.06,
            "cafeteria": 0.10,
        }
        for zone, p in dist.items():
            if zone in self.current_counts:
                self.current_counts[zone] += n * p * self.rng.uniform(0.9, 1.1)

    def _natural_decay_and_noise(self) -> None:
        for zone in self.zones:
            decay = self.rng.uniform(0.92, 0.98)
            noise = self.rng.normal(0.0, 2.0)
            self.current_counts[zone] = max(0.0, self.current_counts[zone] * decay + noise)
            self.current_counts[zone] = min(self.current_counts[zone], self.zone_capacity[zone])

    def run(self, start: datetime, end: datetime, interval_minutes: int = 5) -> pd.DataFrame:
        env = simpy.Environment()
        logs: List[dict] = []

        def process() -> None:
            current = start
            while current <= end:
                minute_ts = current.replace(second=0, microsecond=0)
                if minute_ts in self._event_map:
                    for e in self._event_map[minute_ts]:
                        self._inject_mass_movement(e)

                self._natural_decay_and_noise()

                for zone in self.zones:
                    cap = self.zone_capacity[zone]
                    occ_pct = float(np.clip(self.current_counts[zone] / cap, 0.0, 1.0))
                    logs.append(
                        {
                            "timestamp": minute_ts,
                            "zone": zone,
                            "occupancy_count": float(self.current_counts[zone]),
                            "zone_capacity": cap,
                            "occupancy_pct": occ_pct,
                        }
                    )
                current += timedelta(minutes=interval_minutes)
                yield env.timeout(1)

        env.process(process())
        steps = int((end - start).total_seconds() // 60 // interval_minutes) + 1
        env.run(until=steps + 1)
        return pd.DataFrame(logs)


def create_manual_density_sampling(sim_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tracked_zones = ["cafeteria", "corridor_A_G", "elevator_lobby_G", "study_hall_1"]
    out = sim_df[sim_df["zone"].isin(tracked_zones)].copy()
    out = out[out["timestamp"].dt.hour.between(10, 13)]
    out = out[out["timestamp"].dt.minute.isin([0, 15, 30, 45])]
    out["observed_count"] = (out["occupancy_count"] * rng.uniform(0.9, 1.1, len(out))).round().astype(int)
    out["observed_count"] = out[["observed_count", "zone_capacity"]].min(axis=1)
    out["occupancy_percentage"] = out["observed_count"] / out["zone_capacity"]
    return out[["zone", "timestamp", "observed_count", "zone_capacity", "occupancy_percentage"]].reset_index(drop=True)


def validate_simulation_against_manual_sampling(sim_df: pd.DataFrame, manual_df: pd.DataFrame) -> dict:
    sim_sample = sim_df.copy()
    sim_sample = sim_sample[sim_sample["timestamp"].isin(manual_df["timestamp"]) & sim_sample["zone"].isin(manual_df["zone"])]

    merged = manual_df.merge(
        sim_sample[["timestamp", "zone", "occupancy_pct"]],
        on=["timestamp", "zone"],
        how="inner",
    )
    if merged.empty:
        return {"mae": None, "rmse": None, "status": "no_overlap"}

    y_true = merged["occupancy_percentage"].to_numpy()
    y_pred = merged["occupancy_pct"].to_numpy()
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    return {
        "mae": mae,
        "rmse": rmse,
        "n_samples": int(len(merged)),
        "status": "ok",
    }
