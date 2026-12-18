"""Small Linux correctness model for Phase 3. Standard library only.

One writer, one namespace, ordinary CPU file I/O. Designed for fault injection,
not for serving. Use a private, dedicated local directory. Initialization fails
closed on mismatched formats, damaged metadata or a second writer.
"""
from collections import Counter, OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, asdict
import fcntl
import hashlib
import heapq
import json
import os
from pathlib import Path
import struct
import time
import uuid
import zlib


class Corrupt(Exception):
    pass


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Layout:
    namespace: str
    budget: int = 100_000_000_000_000
    stride: int = 64 * 57344
    per_segment: int = 1024
    high_pct: int = 95
    low_pct: int = 90

    def __post_init__(self):
        if (not self.namespace or self.budget <= 0 or self.stride <= 0
                or self.stride % 4096 or self.per_segment < 1
                or not 0 <= self.low_pct < self.high_pct <= 100
                or self.high < 1 or self.low >= self.high):
            raise ValueError("invalid layout or watermarks")

    @property
    def slots(self):
        return self.budget // self.stride

    @property
    def high(self):
        return self.budget * self.high_pct // (100 * self.stride)

    @property
    def low(self):
        return self.budget * self.low_pct // (100 * self.stride)

    def address(self, slot):
        if not 0 <= slot < self.slots:
            raise IndexError("slot outside quota")
        segment, index = divmod(slot, self.per_segment)
        return segment, index * self.stride

    def key(self, parent, chunk):
        """Stand-in for a namespaced vLLM OffloadKey, never use for real KV."""
        return sha(encode([self.namespace, parent, chunk]))


@dataclass(frozen=True)
class Record:
    key: str
    parent: str | None
    slot: int
    generation: int
    digest: str
    expires: int


def payload_hash(key, slot, gen, data):
    return sha(encode([key, slot, gen]) + data)


def write_all(fd, data):
    v = memoryview(data)
    while v:
        done = os.write(fd, v)
        if done <= 0:
            raise OSError("no progress")
        v = v[done:]


def flush_dir(path):
    fd = os.open(path, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def frame(body):
    h = struct.pack("<4sI", b"KV01", len(body))
    return h + struct.pack("<I", zlib.crc32(h)) + body + hashlib.sha256(body).digest()


def next_frame(f):
    header = f.read(12)
    if len(header) < 12:
        return None  # clean EOF or incomplete final header
    magic, size, crc = struct.unpack("<4sII", header)
    if magic != b"KV01" or zlib.crc32(header[:8]) != crc or size > (1 << 30):
        raise Corrupt("invalid frame header")
    body, tag = f.read(size), f.read(32)
    if len(body) != size or len(tag) < 32:
        return None  # incomplete final frame
    if hashlib.sha256(body).digest() != tag:
        raise Corrupt("frame digest mismatch")
    return json.loads(body)


def read_one(path):
    with path.open("rb") as f:
        obj = next_frame(f)
        if obj is None or f.read(1):
            raise Corrupt("bad metadata file")
        return obj


def durable_file(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        write_all(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)


class Store:
    """Reference state machine. Calls are serialized on a single thread.

    Every PUT and DELETE has its own synced frame. A failed metadata operation
    poisons this instance. Close and recover before any more reads or writes.
    """
    def __init__(self, root, layout, *, hook=lambda point: None, clock=time.time,
                 anonymous_first=32):
        self.root, self.cfg, self.hook = Path(root), layout, hook
        self.clock, self.first = clock, anonymous_first
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.lock = (self.root / "LOCK").open("a+b")
        self.dead, self.log = False, None
        self.rows, self.used = {}, {}
        self.pins, self.children = Counter(), Counter()
        self.leases = {}
        self.prob, self.hot, self.seen = OrderedDict(), OrderedDict(), OrderedDict()
        self.holes, self.frontier = [], 0
        self.seq, self.reclaim = 0, False
        self.epoch = uuid.uuid4().hex
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if (self.root / "CURRENT").exists():
                self._recover()
            elif any(p.name != "LOCK" for p in self.root.iterdir()):
                raise Corrupt("nonempty directory without CURRENT")
            else:
                self.checkpoint()
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.dead = True
        if self.log is not None:
            self.log.close()
        self.lock.close()

    def _ready(self):
        if self.dead:
            raise RuntimeError("inactive store, reopen required")

    def _install(self, r):
        if (r.key in self.rows or r.slot in self.used or r.generation <= 0
                or (r.parent is not None and r.parent not in self.rows)):
            raise Corrupt("duplicate key, slot or missing parent")
        self.cfg.address(r.slot)
        self.rows[r.key] = r
        self.used[r.slot] = r.key
        self.prob[r.key] = None
        if r.parent is not None:
            self.children[r.parent] += 1
        self.frontier = max(self.frontier, r.slot + 1)

    def _remove(self, r):
        if self.rows.get(r.key) != r or self.children[r.key] or self.pins[r.key]:
            raise Corrupt("stale or non-leaf deletion")
        del self.rows[r.key], self.used[r.slot]
        self.hot.pop(r.key, None)
        self.prob.pop(r.key, None)
        if r.parent is not None:
            self.children[r.parent] -= 1
        self.children.pop(r.key, None)

    def _recover(self):
        token = read_one(self.root / "CURRENT")["id"]
        if uuid.UUID(hex=token).hex != token:
            raise Corrupt("invalid manifest identity")
        image = read_one(self.root / ("snap." + token))
        if image["layout"] != asdict(self.cfg) or image["id"] != token or image["v"] != 1:
            raise Corrupt("incompatible namespace or geometry")
        self.seq = image["seq"]
        for row in image["rows"]:
            r = Record(**row)
            if r.generation > self.seq:
                raise Corrupt("future generation")
            self._install(r)
        self.log = (self.root / ("wal." + token)).open("r+b", buffering=0)
        self.token = token
        while True:
            start = self.log.tell()
            op = next_frame(self.log)
            if op is None:
                if self.log.tell() != start:
                    self.log.truncate(start)
                    os.fsync(self.log.fileno())
                self.log.seek(start)
                break
            if op["id"] != token or op["lsn"] != self.seq + 1:
                raise Corrupt("wrong journal or sequence gap")
            r = Record(**op["row"])
            if op["kind"] == "put" and r.generation == op["lsn"]:
                self._install(r)
            elif op["kind"] == "del":
                self._remove(r)
            else:
                raise Corrupt("invalid journal operation")
            self.seq += 1
        self.holes = [i for i in range(self.frontier) if i not in self.used]
        heapq.heapify(self.holes)
        self.reclaim = len(self.rows) >= self.cfg.high

    def checkpoint(self):
        """Stop-the-writer checkpoint for small tests, never hold a vLLM lock here."""
        self._ready()
        new = uuid.uuid4().hex
        snap, wal = self.root / ("snap." + new), self.root / ("wal." + new)
        tmp = self.root / ("CURRENT." + new)
        try:
            rows = sorted(self.rows.values(), key=lambda x: x.generation)
            image = dict(v=1, layout=asdict(self.cfg), id=new, seq=self.seq,
                         rows=[asdict(r) for r in rows])
            durable_file(snap, frame(encode(image)))
            durable_file(wal, b"")
            flush_dir(self.root)
            self.hook("checkpoint_files")
            durable_file(tmp, frame(encode({"id": new})))
            os.replace(tmp, self.root / "CURRENT")
            flush_dir(self.root)
            self.hook("checkpoint_published")
            if self.log is not None:
                self.log.close()
            self.log = wal.open("r+b", buffering=0)
            self.token = new
            for p in self.root.iterdir():
                head, _, tail = p.name.partition(".")
                if (head in {"snap", "wal", "CURRENT"} and len(tail) == 32
                        and all(c in "0123456789abcdef" for c in tail)
                        and p not in (snap, wal)):
                    p.unlink()
            flush_dir(self.root)
        except BaseException:
            self.dead = True
            raise

    def _commit(self, kind, row):
        self._ready()
        op = dict(id=self.token, lsn=self.seq+1, kind=kind, row=asdict(row))
        try:
            buf = frame(encode(op))
            write_all(self.log.fileno(), buf[:20])
            self.hook(kind + "_torn")
            write_all(self.log.fileno(), buf[20:])
            os.fdatasync(self.log.fileno())
            self.hook(kind + "_durable")
            if kind == "put":
                self._install(row)
            else:
                self._remove(row)
                heapq.heappush(self.holes, row.slot)
            self.seq += 1
        except BaseException:
            self.dead = True
            raise

    def _locate(self, slot):
        seg, off = self.cfg.address(slot)
        return self.root / f"seg.{seg:012d}", off

    def _live(self, key):
        r = self.rows.get(key)
        return bool(r and (r.expires == 0 or r.expires > self.clock()))

    def _chain_ok(self, key):
        while key is not None:
            if not self._live(key):
                return False
            key = self.rows[key].parent
        return True

    def _admit(self, key, session, position, request):
        if session or position <= self.first:
            return True
        if not request:
            return False
        old = self.seen.pop(key, None)
        self.seen[key] = request
        if len(self.seen) > 65536:
            self.seen.popitem(last=False)
        return old is not None and old != request

    def offer(self, chain, *, session=False, request=None, expires=0):
        """Offer an ordered full chain. Remember later anonymous sightings even
        when an earlier record failed admission. Skip all descendants of a gap.
        The caller supplies the exact key for each chunk and its payload bytes.
        """
        self._ready()
        accepted = []
        parent = None
        gap = False
        for position, (key, data) in enumerate(chain, 1):
            if gap:
                if not session and request and position > self.first:
                    self._admit(key, False, position, request)
                continue
            if key in self.rows:
                gap = not self._live(key) or self.rows[key].parent != parent
            elif self.put(key, parent, data, session=session, request=request, expires=expires):
                accepted.append(key)
            else:
                gap = True
            parent = key
        return accepted

    def put(self, key, parent, data, *, session=False, request=None, expires=0):
        """Pass committed full records in prefix order. False means skip this fill."""
        self._ready()
        if len(data) != self.cfg.stride or not key:
            raise ValueError("expected one complete aligned record and key")
        if key in self.rows or (expires and expires <= self.clock()):
            return False
        position, ancestor = 1, parent
        while ancestor is not None:
            if not self._live(ancestor):
                return False
            ancestor = self.rows[ancestor].parent
            position += 1
        if not self._admit(key, session, position, request):
            return False
        # Protect the chain being extended even while making room.
        if len(self.rows) >= self.cfg.high:
            self.reclaim = True
            if not self.evict_one(exclude=parent):
                return False
        slot = heapq.heappop(self.holes) if self.holes else self.frontier
        path, off = self._locate(slot)
        gen = self.seq + 1
        r = Record(key, parent, slot, gen, payload_hash(key, slot, gen, data), expires)
        try:
            fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                if os.pwrite(fd, data, off) != self.cfg.stride:
                    raise OSError("short payload write")
                os.fdatasync(fd)
            finally:
                os.close(fd)
            flush_dir(self.root)
            self.hook("payload_durable")
            self._commit("put", r)
        except BaseException:
            self.dead = True
            raise
        if len(self.rows) >= self.cfg.high:
            self.reclaim = True
        return True

    def _touch(self, key):
        self.prob.pop(key, None)
        self.hot[key] = None
        self.hot.move_to_end(key)
        while len(self.hot) > max(1, self.cfg.high * 7 // 10):
            cold, _ = self.hot.popitem(last=False)
            self.prob[cold] = None

    def evict_one(self, exclude=None):
        self._ready()
        victim = None
        for queue in (self.prob, self.hot):
            for k in queue:
                if k == exclude or self.pins[k] or self.children[k]:
                    continue
                if not self._chain_ok(k):
                    victim = k
                    break
                if victim is None:
                    victim = k
            if victim is not None and not self._chain_ok(victim):
                break
        if victim is None:
            return False
        self._commit("del", self.rows[victim])
        return True

    def maintain(self, limit=32):
        self._ready()
        n = 0
        while self.reclaim and len(self.rows) > self.cfg.low and n < limit:
            if not self.evict_one():
                break
            n += 1
        if len(self.rows) <= self.cfg.low:
            self.reclaim = False
        return n

    @contextmanager
    def lease(self, keys):
        """Model commit_hits on an exact, complete chain. The caller selects its prefix."""
        self._ready()
        rows = []
        parent = None
        for key in keys:
            if not self._live(key) or self.rows[key].parent != parent:
                raise KeyError(key)
            rows.append(self.rows[key])
            parent = key
        for r in rows:
            self.pins[r.key] += 1
        token = uuid.uuid4().hex
        self.leases[token] = tuple(rows)
        try:
            yield self.epoch, token
        finally:
            del self.leases[token]
            for r in rows:
                self.pins[r.key] -= 1
                if not self.pins[r.key]:
                    del self.pins[r.key]

    def read(self, lease):
        """Verify the entire set before returning any bytes to the caller."""
        self._ready()
        epoch, token = lease
        if epoch != self.epoch or token not in self.leases:
            raise KeyError("inactive lease")
        rows = self.leases[token]
        out = []
        for r in rows:
            if self.rows.get(r.key) != r or not self.pins[r.key] or not self._live(r.key):
                raise KeyError("stale, expired or unpinned")
            path, off = self._locate(r.slot)
            try:
                fd = os.open(path, os.O_RDONLY)
                try:
                    data = os.pread(fd, self.cfg.stride, off)
                finally:
                    os.close(fd)
                if len(data) != self.cfg.stride or payload_hash(r.key, r.slot, r.generation, data) != r.digest:
                    raise Corrupt("payload verification failed")
            except (Corrupt, OSError):
                self.dead = True  # conservative quarantine for this reference process
                raise
            out.append(data)
        for r in rows:
            self._touch(r.key)
        return out
