from __future__ import annotations

from pathlib import Path
import sys
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from retailrocket_prepare_data import assign_sessions, build_features


class RetailRocketPipelineTest(unittest.TestCase):
    def test_gap_creates_session_and_transaction_is_not_feature(self) -> None:
        events = pd.DataFrame({
            "visitorid": [1, 1, 1, 1],
            "event": ["view", "addtocart", "view", "transaction"],
            "itemid": [10, 10, 11, 11],
            "transactionid": [pd.NA, pd.NA, pd.NA, "t1"],
            "event_time": pd.to_datetime(["2015-01-01 00:00:00Z", "2015-01-01 00:05:00Z", "2015-01-01 00:10:00Z", "2015-01-01 00:15:00Z"]),
        }).sort_values(["visitorid", "event_time"])
        features = build_features(assign_sessions(events, 30))
        positive = features.loc[features["label"].eq(1)].iloc[0]
        self.assertEqual(len(features), 1)
        self.assertEqual(int(positive["n_events"]), 3)
        self.assertEqual(int(positive["n_cart"]), 1)
        self.assertNotIn("transaction", features["last_event"].tolist())

    def test_visitor_split_is_consistent(self) -> None:
        events = pd.DataFrame({
            "visitorid": [1, 1, 1, 2, 2, 2], "event": ["view"] * 6,
            "itemid": [1, 2, 3, 4, 5, 6], "transactionid": [pd.NA] * 6,
            "event_time": pd.to_datetime(["2015-01-01 00:00:00Z", "2015-01-01 00:05:00Z", "2015-01-01 00:10:00Z", "2015-01-01 00:00:00Z", "2015-01-01 00:05:00Z", "2015-01-01 00:10:00Z"]),
        })
        features = build_features(assign_sessions(events, 30))
        self.assertTrue((features.groupby("visitorid")["split"].nunique() == 1).all())

    def test_exactly_thirty_minutes_stays_in_one_session(self) -> None:
        events = pd.DataFrame({
            "visitorid": [1, 1, 1], "event": ["view", "view", "view"],
            "itemid": [1, 2, 3], "transactionid": [pd.NA] * 3,
            "event_time": pd.to_datetime(["2015-01-01 00:00:00Z", "2015-01-01 00:30:00Z", "2015-01-01 01:00:01Z"]),
        })
        session_ids = assign_sessions(events, 30)["session_id"].tolist()
        self.assertEqual(session_ids[0], session_ids[1])
        self.assertNotEqual(session_ids[1], session_ids[2])


if __name__ == "__main__":
    unittest.main()
