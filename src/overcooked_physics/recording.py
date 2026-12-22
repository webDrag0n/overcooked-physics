import dataclasses
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from overcooked_physics.official import ACTION_NAMES, NAME_ACTIONS

SCHEMA_VERSION = "4.0"


def to_jsonable(value):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float in trajectory: {value}")
        return value
    if isinstance(value, np.generic):
        return to_jsonable(value.item())
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value):
        return to_jsonable(dataclasses.asdict(value))
    if isinstance(value, SimpleNamespace):
        return to_jsonable(vars(value))
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(item) for item in value]
    raise TypeError(f"Cannot serialize {type(value)!r} to trajectory JSON")


def write_json(path, value):
    Path(path).write_text(
        json.dumps(to_jsonable(value), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_action(action, agent_idx=None):
    from numbers import Integral

    from overcooked_ai_py.mdp.actions import Action

    if isinstance(action, dict):
        operator = action.get("action", action.get("operator"))
        if operator is None:
            raise ValueError(f"Skill action has no operator: {action!r}")
        kwargs = {key: value for key, value in action.items() if key not in ("action", "operator")}
        return {"operator": operator, "kwargs": to_jsonable(kwargs)}
    if isinstance(action, str) and action not in NAME_ACTIONS:
        return {"operator": action, "kwargs": {}}
    if action is None:
        action = Action.STAY
    elif isinstance(action, Integral):
        action = Action.INDEX_TO_ACTION[int(action)]
    if action not in ACTION_NAMES:
        raise ValueError(f"Not an official Overcooked action: {action!r}")
    return {"operator": ACTION_NAMES[action], "kwargs": {}}


def action_from_record(record):
    if record is None:
        return None
    if record["operator"] in NAME_ACTIONS and not record.get("kwargs"):
        return NAME_ACTIONS[record["operator"]]
    return {"action": record["operator"], **record.get("kwargs", {})}


def read_records(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                record = json.loads(line)
                record["line_number"] = line_number
                yield record


class TrajectoryRecorder:
    def __init__(self, path, metadata):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.transitions = 0
        self._closed = False
        self._raw = self.path.open("wb")
        if self.path.suffix == ".gz":
            compressed = gzip.GzipFile(filename="", mode="wb", fileobj=self._raw, mtime=0)
            self._stream = io.TextIOWrapper(compressed, encoding="utf-8")
        else:
            self._stream = io.TextIOWrapper(self._raw, encoding="utf-8")
        self._write({"record_type": "episode_start", **to_jsonable(metadata)})

    def _write(self, record):
        if self._closed:
            raise RuntimeError("Trajectory recorder is closed")
        record = {"schema_version": SCHEMA_VERSION, **to_jsonable(record)}
        self._stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")

    def append(self, transition):
        self._write({"record_type": "transition", **transition})
        self.transitions += 1

    def finish(self, result):
        self._write({"record_type": "episode_end", "result": result})
        self.close()

    def abort(self, error):
        if not self._closed:
            self._write(
                {
                    "record_type": "episode_end",
                    "incomplete": True,
                    "error": {"type": type(error).__name__, "message": str(error)},
                }
            )
            self.close()

    def close(self):
        if not self._closed:
            self._stream.close()
            if not self._raw.closed:
                self._raw.flush()
                self._raw.close()
            self._closed = True

    def artifact(self):
        if not self._closed:
            raise RuntimeError("Close the trajectory before computing its artifact metadata")
        return {
            "path": self.path.name,
            "format": "jsonl.gz" if self.path.suffix == ".gz" else "jsonl",
            "transitions": self.transitions,
            "bytes": self.path.stat().st_size,
            "sha256": file_sha256(self.path),
        }
