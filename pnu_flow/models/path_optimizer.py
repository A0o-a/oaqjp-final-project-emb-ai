"""
Citations (open-source):
- NetworkX: https://networkx.org/
- NumPy: https://numpy.org/
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import networkx as nx
import numpy as np

from pnu_flow.config import MODEL_CFG


@dataclass
class HybridPathOptimizer:
    graph: nx.DiGraph
    penalty_factor: float = MODEL_CFG.penalty_factor
    confidence_threshold: float = MODEL_CFG.confidence_threshold

    def _edge_cost(self, u: str, v: str, occupancy_pred: Dict[str, float], confidence: Dict[str, float]) -> float:
        base = self.graph[u][v]["base_weight"]
        occ = float(np.clip(occupancy_pred.get(v, 0.0), 0.0, 1.0))
        conf = float(np.clip(confidence.get(v, 1.0), 0.0, 1.0))
        if conf < self.confidence_threshold:
            return base
        return base + (occ * self.penalty_factor * base)

    def _heuristic(self, a: str, b: str) -> float:
        if a == b:
            return 0.0
        return 1.0

    def find_path(
        self,
        source: str,
        target: str,
        occupancy_pred: Dict[str, float],
        confidence: Dict[str, float],
    ) -> Tuple[list, float, bool]:
        low_conf = any(c < self.confidence_threshold for c in confidence.values())

        if low_conf:
            path = nx.shortest_path(self.graph, source=source, target=target, weight="base_weight")
            cost = float(
                sum(self.graph[path[i]][path[i + 1]]["base_weight"] for i in range(len(path) - 1))
            )
            return path, cost, True

        def weight_fn(u: str, v: str, attrs: dict) -> float:
            return self._edge_cost(u, v, occupancy_pred, confidence)

        path = nx.astar_path(self.graph, source, target, heuristic=self._heuristic, weight=weight_fn)
        cost = float(sum(weight_fn(path[i], path[i + 1], self.graph[path[i]][path[i + 1]]) for i in range(len(path) - 1)))
        return path, cost, False
