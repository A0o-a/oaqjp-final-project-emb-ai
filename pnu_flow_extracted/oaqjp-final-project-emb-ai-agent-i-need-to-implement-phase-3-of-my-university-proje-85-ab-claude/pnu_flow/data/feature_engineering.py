"""
Citations (open-source):
- Pandas: https://pandas.pydata.org/
- NumPy: https://numpy.org/
- scikit-learn: https://scikit-learn.org/
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from pnu_flow.config import MODEL_CFG


@dataclass
class FeatureBuilder:
    lookback_steps: int = MODEL_CFG.lookback_steps

    def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        data = df.copy().sort_values(["zone", "timestamp"]).reset_index(drop=True)
        data["hour"] = data["timestamp"].dt.hour
        data["minute"] = data["timestamp"].dt.minute
        data["dow"] = data["timestamp"].dt.dayofweek
        data["is_class_end_window"] = data["minute"].isin([10, 15, 45, 50]).astype(int)

        for lag in range(1, self.lookback_steps + 1):
            data[f"lag_{lag}"] = data.groupby("zone")["occupancy_pct"].shift(lag)

        data = data.dropna().reset_index(drop=True)
        return data

    def encode_zone(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
        zones = sorted(data["zone"].unique())
        z2i = {z: i for i, z in enumerate(zones)}
        out = data.copy()
        out["zone_id"] = out["zone"].map(z2i)
        return out, z2i

    def prepare_sequences(self, data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, MinMaxScaler, list]:
        feature_cols = ["hour", "minute", "dow", "zone_id", "is_class_end_window"] + [
            f"lag_{i}" for i in range(1, self.lookback_steps + 1)
        ]
        scaler = MinMaxScaler()
        X = scaler.fit_transform(data[feature_cols])
        y = data["occupancy_pct"].to_numpy().reshape(-1, 1)
        X = X.reshape(X.shape[0], 1, X.shape[1])
        return X.astype(np.float32), y.astype(np.float32), scaler, feature_cols
