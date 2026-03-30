"""
Citations (open-source):
- Pandas: https://pandas.pydata.org/
- NumPy: https://numpy.org/
- scikit-learn: https://scikit-learn.org/
- PyTorch: https://pytorch.org/
- SimPy: https://simpy.readthedocs.io/
"""

from __future__ import annotations

import pickle
from datetime import datetime

import numpy as np
from sklearn.model_selection import train_test_split

from pnu_flow.config import EVAL_CFG, PATHS, ensure_directories
from pnu_flow.data.data_simulation import (
    OccupancySimulator,
    create_manual_density_sampling,
    validate_simulation_against_manual_sampling,
)
from pnu_flow.data.feature_engineering import FeatureBuilder
from pnu_flow.data.generate_timetable import TimetableGenerator, expand_timetable_to_week_events
from pnu_flow.models.lstm_model import LSTMTrainer, predict_with_confidence, save_model
from pnu_flow.utils.performance_analysis import compute_regression_metrics


def run_training_pipeline() -> dict:
    ensure_directories()

    timetable_df = TimetableGenerator(seed=42).generate(n_sections=120)
    events_df = expand_timetable_to_week_events(timetable_df, reference_date="2026-03-22")

    sim = OccupancySimulator(events_df, seed=42)
    start = datetime.fromisoformat("2026-03-22 07:00")
    end = datetime.fromisoformat("2026-03-26 20:00")
    sim_df = sim.run(start=start, end=end, interval_minutes=5)

    manual_df = create_manual_density_sampling(sim_df, seed=42)
    validation_report = validate_simulation_against_manual_sampling(sim_df, manual_df)

    fb = FeatureBuilder()
    feat_df = fb.build_features(sim_df)
    feat_df, zone_mapping = fb.encode_zone(feat_df)
    X, y, scaler, feature_cols = fb.prepare_sequences(feat_df)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    trainer = LSTMTrainer()
    model = trainer.fit(X_train, y_train)
    y_pred, y_conf = predict_with_confidence(model, X_test)

    metrics = compute_regression_metrics(y_test.reshape(-1), y_pred.reshape(-1))
    acceptance_passed = metrics["mae"] <= EVAL_CFG.mae_acceptance_threshold

    save_model(model, PATHS.models_dir / "lstm_model.pt")
    with open(PATHS.scalers_dir / "feature_scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open(PATHS.artifacts_dir / "zone_mapping.pkl", "wb") as f:
        pickle.dump(zone_mapping, f)
    with open(PATHS.artifacts_dir / "feature_columns.pkl", "wb") as f:
        pickle.dump(feature_cols, f)

    sim_df.to_csv(PATHS.data_dir / "simulated_occupancy.csv", index=False)
    manual_df.to_csv(PATHS.data_dir / "manual_density_sampling.csv", index=False)

    return {
        "status": "completed",
        "validation_report": validation_report,
        "metrics": metrics,
        "mae_acceptance_threshold": EVAL_CFG.mae_acceptance_threshold,
        "acceptance_passed": acceptance_passed,
        "avg_confidence": float(np.mean(y_conf)),
        "artifacts_dir": str(PATHS.artifacts_dir),
    }
