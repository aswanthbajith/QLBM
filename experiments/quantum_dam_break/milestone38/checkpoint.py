"""Crash-safe snapshots of simulated basis registers and the independent reference."""

from contextlib import contextmanager
from hashlib import sha256
import fcntl
import json
import os
from pathlib import Path
import tempfile

import numpy as np


def durable_replace(tmp, target):
    os.replace(tmp, target)
    directory = os.open(target.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


@contextmanager
def exclusive_run(directory):
    with (directory / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"another process is using {directory}") from exc
        yield


class Checkpoint:
    """Commit bank prefixes first, then atomically publish their digest and diagnostics."""

    def __init__(self, directory, metadata, initial, hydrostatic_offset):
        self.history_file = directory / "history.u64"
        self.state_file = directory / "checkpoint.npz"
        signature = sha256(json.dumps(metadata, sort_keys=True).encode())
        signature.update(np.ascontiguousarray(initial))
        signature.update(np.ascontiguousarray(hydrostatic_offset))
        self.signature = signature.hexdigest()
        self.rolling = sha256()
        self.saved = 0

    def save(self, banks, bank, index, **state):
        if index + 1 <= self.saved:
            raise ValueError("checkpoint must advance")
        block = banks[self.saved * bank : (index + 1) * bank]
        with self.history_file.open(
            "r+b" if self.history_file.exists() else "w+b"
        ) as f:
            f.seek(self.saved * bank * banks.strides[0])
            f.write(memoryview(block).cast("B"))
            f.truncate()
            f.flush()
            os.fsync(f.fileno())
        self.rolling.update(block)
        with tempfile.NamedTemporaryFile(dir=self.state_file.parent, delete=False) as f:
            tmp = Path(f.name)
            try:
                np.savez(
                    f,
                    signature=self.signature,
                    digest=self.rolling.hexdigest(),
                    step=index,
                    **state,
                )
                f.flush()
                os.fsync(f.fileno())
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
        durable_replace(tmp, self.state_file)
        self.saved = index + 1

    def restore(self, banks, bank, steps):
        with np.load(self.state_file, allow_pickle=False) as data:
            if str(data["signature"]) != self.signature:
                raise ValueError("checkpoint configuration or initial data differs")
            index = int(data["step"])
            if not 0 <= index <= steps:
                raise ValueError("checkpoint outside requested trajectory")
            number = (index + 1) * bank
            target = memoryview(banks[:number]).cast("B")
            with self.history_file.open("rb") as f:
                if f.readinto(target) != len(target):
                    raise ValueError("truncated population history")
            self.rolling.update(target)
            if self.rolling.hexdigest() != str(data["digest"]):
                raise ValueError("population history digest mismatch")
            self.saved = index + 1
            return index, {
                name: data[name]
                for name in data.files
                if name not in ("signature", "digest", "step")
            }
