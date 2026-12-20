"""Exact reuse of atlas window results between neighbouring crops.

Every crop runs atlas-mini-h on 27 windows of 128^3 at offsets 0/64/128 along each axis. Crops sit on a stride-128 grid,
so the window at offset 128 of one crop is the window at offset 0 of the next one: the same voxels. A window's result
(band, normal) depends only on its own voxels (atlas standardises each window by itself; the orientation towards the
scroll centre is applied afterwards, per crop), and the MPS/CUDA/CPU forward is repeatable, so reusing it changes
nothing in the output. Interior crops then need 12 new windows instead of 27 (8 if whole planes could be kept).

All-zero windows (outside the scroll mask) give one fixed result that is computed once and kept.

WindowCache keeps a result only while a later crop in the run order still needs it (the order is known in advance), and
under a memory budget drops the entry needed furthest in the future (Belady), so the budget never changes results,
only how many windows are recomputed. crop_order() picks a traversal that keeps most reuse inside a modest budget.
"""
from __future__ import annotations

import heapq
from collections import deque

import numpy as np

WIN, STEP = 128, 64
CORNERS = list(np.ndindex(3, 3, 3))  # same order as pipeline.predict_surface_atlas
ENTRY_BYTES = 4 * WIN**3 * 4  # band + 3 normal channels, float32


def window_key(origin, corner) -> tuple:
    return tuple(int(o) + STEP * int(c) for o, c in zip(origin, corner))


class WindowCache:
    def __init__(self, max_bytes: float = 8e9):
        self.cap = max(int(max_bytes // ENTRY_BYTES), 0)
        self.store: dict = {}
        self.future: dict = {}
        self.now = 0
        self.zero = None
        self.hits = self.misses = self.zero_hits = 0

    def plan(self, origins):
        """origins in the order they will be processed."""
        self.future = {}
        for i, o in enumerate(origins):
            for c in CORNERS:
                self.future.setdefault(window_key(o, c), deque()).append(i)

    def _next(self, key, after):
        q = self.future.get(key)
        while q and q[0] < after:
            q.popleft()
        return q[0] if q else None

    def begin(self, i: int):
        """Called before crop i (its index in the planned order); drops entries no later crop needs."""
        self.now = i
        for k in [k for k in self.store if self._next(k, i) is None]:
            del self.store[k]

    def get(self, key, raw_window):
        if not raw_window.any():
            if self.zero is not None:
                self.zero_hits += 1
            return self.zero
        hit = self.store.get(key)
        if hit is not None:
            self.hits += 1
        return hit

    def put(self, key, raw_window, result):
        if not raw_window.any():
            self.zero = result
            return
        self.misses += 1
        nxt = self._next(key, self.now + 1)
        if nxt is None or self.cap == 0:
            return
        if len(self.store) >= self.cap:
            far, far_key = max((self._next(k, self.now + 1) or 1 << 62, k) for k in self.store)
            if far <= nxt:
                return
            del self.store[far_key]
        self.store[key] = result

    def stats(self) -> str:
        n = self.hits + self.misses
        return (f"atlas windows: {self.misses} computed, {self.hits} reused ({100 * self.hits / max(n, 1):.0f}%), "
                f"{self.zero_hits} all-zero reused; cache {len(self.store)}/{self.cap} entries")


def crop_order(origins, tile=(4, 8, 8)):
    """Process crops tile by tile (tiles of tz x ty x tx crops, in z, y, x order); inside a tile y, then x, then z
    fastest. Neighbours inside a tile reuse windows within a small budget. The order never changes any crop's result."""
    if not origins:
        return []
    zs, ys, xs = (sorted({o[i] for o in origins}) for i in range(3))
    iz, iy, ix = ({v: n for n, v in enumerate(a)} for a in (zs, ys, xs))
    tz, ty, tx = tile

    def k(o):
        a, b, c = iz[o[0]], iy[o[1]], ix[o[2]]
        return (a // tz, b // ty, c // tx, b, c, a)

    return sorted(origins, key=k)


def simulate(order, max_bytes: float) -> float:
    """New atlas windows per crop for this order and budget (no data; same policy as WindowCache, heap-based)."""
    cap = int(max_bytes // ENTRY_BYTES)
    future: dict = {}
    for i, o in enumerate(order):
        for c in CORNERS:
            future.setdefault(window_key(o, c), deque()).append(i)
    store: dict = {}  # key -> next use
    heap: list = []  # (-next_use, key) lazy
    misses = 0
    for i, o in enumerate(order):
        for c in CORNERS:
            key = window_key(o, c)
            q = future[key]
            while q and q[0] <= i:
                q.popleft()
            nxt = q[0] if q else None
            if key in store:
                if nxt is None:
                    del store[key]
                else:
                    store[key] = nxt
                    heapq.heappush(heap, (-nxt, key))
                continue
            misses += 1
            if nxt is None or cap == 0:
                continue
            while len(store) >= cap:
                neg, k = heapq.heappop(heap)
                if store.get(k) != -neg:
                    continue
                if -neg <= nxt:
                    heapq.heappush(heap, (neg, k))
                    break
                del store[k]
            if len(store) < cap:
                store[key] = nxt
                heapq.heappush(heap, (-nxt, key))
    return misses / max(len(order), 1)
