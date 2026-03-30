"""
Citations (open-source):
- NumPy: https://numpy.org/
- Pandas: https://pandas.pydata.org/
- NetworkX: https://networkx.org/
- PyTorch: https://pytorch.org/
"""

from __future__ import annotations

import pickle
from datetime import datetime
from typing import Dict

import numpy as np
import pandas as pd

from pnu_flow.config import MODEL_CFG, PATHS
from pnu_flow.data.feature_engineering import FeatureBuilder
from pnu_flow.models.graph_builder import build_ccis_graph
from pnu_flow.models.lstm_model import load_model, predict_with_confidence
from pnu_flow.models.path_optimizer import HybridPathOptimizer


def _load_artifacts():
    with open(PATHS.scalers_dir / "feature_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(PATHS.artifacts_dir / "zone_mapping.pkl", "rb") as f:
        zone_mapping = pickle.load(f)
    with open(PATHS.artifacts_dir / "feature_columns.pkl", "rb") as f:
        feature_cols = pickle.load(f)
    model = load_model(PATHS.models_dir / "lstm_model.pt", input_size=len(feature_cols))
    return scaler, zone_mapping, feature_cols, model


def _build_zone_feature_frame(timestamp: datetime, zones: list, zone_mapping: Dict[str, int]) -> pd.DataFrame:
    rows = []
    for z in zones:
        rows.append(
            {
                "zone": z,
                "hour": timestamp.hour,
                "minute": timestamp.minute,
                "dow": timestamp.weekday(),
                "zone_id": zone_mapping.get(z, 0),
                "is_class_end_window": int(timestamp.minute in [10, 15, 45, 50]),
                "lag_1": 0.35,
                "lag_2": 0.32,
                "lag_3": 0.30,
                "lag_4": 0.28,
            }
        )
    return pd.DataFrame(rows)


def query_route(source: str, destination: str, query_time: datetime | None = None) -> dict:
    if query_time is None:
        query_time = datetime.now()

    scaler, zone_mapping, feature_cols, model = _load_artifacts()
    zones = list(zone_mapping.keys())

    feat_df = _build_zone_feature_frame(query_time, zones, zone_mapping)
    X = scaler.transform(feat_df[feature_cols])
    X = X.reshape(X.shape[0], 1, X.shape[1]).astype(np.float32)

    occ_pred, conf_pred = predict_with_confidence(model, X)
    occupancy_map = {z: float(np.clip(o, 0.0, 1.0)) for z, o in zip(zones, occ_pred)}
    confidence_map = {z: float(np.clip(c, 0.0, 1.0)) for z, c in zip(zones, conf_pred)}

    graph = build_ccis_graph()
    optimizer = HybridPathOptimizer(
        graph=graph,
        penalty_factor=MODEL_CFG.penalty_factor,
        confidence_threshold=MODEL_CFG.confidence_threshold,
    )
    path, weighted_cost, used_fallback = optimizer.find_path(
        source=source,
        target=destination,
        occupancy_pred=occupancy_map,
        confidence=confidence_map,
    )

    eta_seconds = int(weighted_cost / 1.2)

    return {
        "query_time": query_time.isoformat(),
        "source": source,
        "destination": destination,
        "path": path,
        "distance_weighted_meters": round(weighted_cost, 2),
        "eta_seconds": eta_seconds,
        "used_shortest_path_fallback": used_fallback,
        "confidence_threshold": MODEL_CFG.confidence_threshold,
        "avg_model_confidence": float(np.mean(list(confidence_map.values()))),
        "occupancy_predictions": occupancy_map,
        "confidence_by_zone": confidence_map,
        "recommendation": {
            "route_quality": "quiet_optimized" if not used_fallback else "standard_shortest",
            "notes": "Fallback used due to low model confidence." if used_fallback else "A* used with dynamic congestion penalties.",
        },
    }
