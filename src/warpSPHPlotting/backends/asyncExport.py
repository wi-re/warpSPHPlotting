"""Background image writes for frame export.

Rendering a frame is cheap next to encoding it: a 2688x768 PNG takes ~26 ms
to compress even at zlib level 1, on the thread that runs the simulation.
`submitImageWrite` moves the encode + write to a small worker pool (PIL
releases the GIL inside the encoder, so it genuinely overlaps with the step
loop); `waitForExports` blocks until every submitted write has finished and
re-raises the first error, and must be called before the files are read
(e.g. before encoding a video from them). Submissions to the same path are
written in order, and a saturated queue applies backpressure to the caller.
"""

from __future__ import annotations

import threading
from concurrent.futures import Future, ThreadPoolExecutor, wait
from os.path import abspath
from typing import Any, Dict

__all__ = ["submitImageWrite", "waitForExports"]

_lock = threading.Lock()
_pool: ThreadPoolExecutor | None = None
_pending: dict[str, Future] = {}
_first_error: BaseException | None = None
#: bound on queued frames, so a renderer faster than the encoder cannot grow
#: memory without limit (each queued frame holds its pixel buffer)
MAX_PENDING = 8


def _write(img, path: str, kwargs: Dict[str, Any]) -> None:
    img.save(path, **kwargs)


def _reap_completed() -> None:
    global _first_error
    for path, future in tuple(_pending.items()):
        if future.done():
            error = future.exception()
            if error is not None and _first_error is None:
                _first_error = error.with_traceback(None)
            del _pending[path]


def submitImageWrite(img, path: str, kwargs: Dict[str, Any]) -> None:
    global _pool
    path = abspath(path)
    # Serialize queue admission so concurrent producers cannot exceed the bound.
    with _lock:
        if _pool is None:
            _pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="frameWriter")
        _reap_completed()
        previous = _pending.get(path)
        if previous is not None:
            # Two frames for the same destination must be written in order.
            wait((previous,))
        elif len(_pending) >= MAX_PENDING:
            wait((next(iter(_pending.values())),))
        _reap_completed()
        _pending[path] = _pool.submit(_write, img, path, dict(kwargs))


def waitForExports() -> None:
    global _first_error
    with _lock:
        # Keep writes registered during the drain so concurrent callers cannot
        # bypass the queue limit or return while these writes are still running.
        wait(tuple(_pending.values()))
        _reap_completed()
        first_error = _first_error
        _first_error = None
    if first_error is not None:
        raise first_error
