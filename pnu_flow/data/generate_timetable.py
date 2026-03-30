"""
Citations (open-source):
- Pandas: https://pandas.pydata.org/
- NumPy: https://numpy.org/
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import List

import numpy as np
import pandas as pd

from pnu_flow.config import SIM_CFG


@dataclass
class TimetableGenerator:
    seed: int = 42

    def __post_init__(self) -> None:
        random.seed(self.seed)
        np.random.seed(self.seed)

    def _class_slots(self) -> List[tuple]:
        return [
            ("08:00", "09:15"),
            ("09:30", "10:45"),
            ("11:00", "12:15"),
            ("12:30", "13:45"),
            ("14:00", "15:15"),
            ("15:30", "16:45"),
        ]

    def generate(self, n_sections: int = 120) -> pd.DataFrame:
        days = SIM_CFG.days
        rooms = ["lecture_hall_201", "corridor_A_2", "corridor_B_2", "study_hall_1"]
        slots = self._class_slots()

        rows = []
        for i in range(n_sections):
            day = random.choice(days)
            start, end = random.choice(slots)
            room = random.choice(rooms)
            floor = 2 if "_2" in room or "201" in room else 1
            rows.append(
                {
                    "course_code": f"CAI{300 + (i % 90)}",
                    "section": f"S{i:03d}",
                    "room_number": room,
                    "floor": floor,
                    "day": day,
                    "start_time": start,
                    "end_time": end,
                    "enrolled_students": int(np.random.randint(18, 52)),
                }
            )

        df = pd.DataFrame(rows)
        return df


def expand_timetable_to_week_events(timetable_df: pd.DataFrame, reference_date: str = "2026-03-22") -> pd.DataFrame:
    base = datetime.fromisoformat(reference_date)
    day_to_offset = {"Sun": 0, "Mon": 1, "Tue": 2, "Wed": 3, "Thu": 4}
    events = []

    for _, row in timetable_df.iterrows():
        offset = day_to_offset[row["day"]]
        d = base + timedelta(days=offset)
        event_ts = datetime.strptime(f"{d.date()} {row['end_time']}", "%Y-%m-%d %H:%M")
        events.append(
            {
                "timestamp": event_ts,
                "course_code": row["course_code"],
                "room_number": row["room_number"],
                "enrolled_students": row["enrolled_students"],
                "day": row["day"],
            }
        )

    return pd.DataFrame(events).sort_values("timestamp").reset_index(drop=True)
