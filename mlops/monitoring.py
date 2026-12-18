"""Structured logging and runtime metrics for the serving API.

Logging: a dedicated logger writes one JSON line per prediction request to
logs/predictions.jsonl (gitignored, so sample lines are pasted into the verification log
instead). Each line has only timestamp, model_version, endpoint and the prediction -- never the
raw request body, personal data, or any other key.

Metrics: a single in-process Monitor exposes three kinds of metric: a counter (total predictions,
total errors), a gauge (share of the last 100 cancel-risk predictions that were flagged), and a
latency distribution (used to report P50/P95/P99). It is not persisted across restarts.
"""
import collections
import json
import logging
import os
import time

LOG_PATH = "logs/predictions.jsonl"


def configure_prediction_logger():
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    logger = logging.getLogger("prediction_log")
    logger.setLevel(logging.INFO)
    logger.propagate = False                          # do not also print to the console/root logger
    if not logger.handlers:
        handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(message)s"))   # the line IS the JSON, no prefix
        logger.addHandler(handler)
    return logger


class Monitor:
    """Counter + gauge + latency distribution, kept in memory by the running API process."""

    def __init__(self, flag_window=100):
        self.total_predictions = 0
        self.total_errors = 0
        self.flag_window = flag_window
        self._recent_flags = collections.deque(maxlen=flag_window)
        self._latencies_ms = []

    # ---- counter
    def record_prediction(self):
        self.total_predictions += 1

    def record_error(self):
        self.total_errors += 1

    # ---- gauge: share of the last `flag_window` cancel-risk predictions that were flagged
    def record_cancel_flag(self, flagged):
        self._recent_flags.append(bool(flagged))

    @property
    def cancel_flag_share(self):
        if not self._recent_flags:
            return 0.0
        return sum(self._recent_flags) / len(self._recent_flags)

    # ---- latency distribution
    def record_latency(self, ms):
        self._latencies_ms.append(ms)

    def percentiles(self, ps=(50, 95, 99)):
        import numpy as np
        if not self._latencies_ms:
            return {p: float("nan") for p in ps}
        arr = np.asarray(self._latencies_ms)
        return {p: float(np.percentile(arr, p)) for p in ps}


monitor = Monitor()
prediction_logger = configure_prediction_logger()


def log_prediction(endpoint, model_version, prediction):
    """One JSON line: timestamp, endpoint, model_version, prediction. Nothing else, ever."""
    prediction_logger.info(json.dumps({
        "timestamp": time.time(), "endpoint": endpoint,
        "model_version": model_version, "prediction": prediction,
    }))