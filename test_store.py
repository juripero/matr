"""Linux crash and policy tests. All I/O stays inside temporary directories."""
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

from store import Corrupt, Layout, Store

A, B, C, D = (bytes([n]) * 4096 for n in range(1, 5))
CFG = Layout("tenant1-modelA", 4*4096, 4096, 2, 100, 50)


def crash(root, point):
    def hook(where):
        if where == point:
            os._exit(61)
    with Store(root, CFG, hook=hook) as s:
        if point.startswith("checkpoint"):
            s.checkpoint()
        else:
            s.evict_one()
            s.put("new", None, B)
    raise AssertionError("crash point not reached")


class Cases(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_100TB_geometry(self):
        cfg = Layout("test")
        self.assertEqual((cfg.slots, cfg.high, cfg.low), (27247837,25885445,24523053))
        self.assertEqual(cfg.address(cfg.slots-1), (26609,220*3670016))
        self.assertEqual(cfg.address(1024), (1,0))
        with self.assertRaises(IndexError):
            cfg.address(cfg.slots)
        with self.assertRaises(IndexError):
            cfg.address(-1)

    def test_crash_matrix(self):
        # Start an independent process for each crash point. Child skips cleanup.
        for point, keys in [
            ("del_torn", ["old"]), ("del_durable", []),
            ("payload_durable", []), ("put_torn", []),
            ("put_durable", ["new"]), ("checkpoint_files", ["old"]),
            ("checkpoint_published", ["old"])
        ]:
            with self.subTest(point=point):
                d = self.root / point
                with Store(d, CFG) as s:
                    self.assertTrue(s.put("old", None, A))
                p = subprocess.run([sys.executable, "-B", __file__, "crash", str(d), point])
                self.assertEqual(p.returncode, 61)
                with Store(d, CFG) as s:
                    self.assertEqual(list(s.rows), keys)
                    for k in keys:
                        with s.lease([k]) as plan:
                            self.assertEqual(s.read(plan), [B if k=="new" else A])
                    self.assertTrue(s.put("later", None, C))
                    s.checkpoint()
                with Store(d, CFG) as s:
                    self.assertEqual(set(s.rows), set(keys + ["later"]))

    def test_lock_layout(self):
        with Store(self.root, CFG) as s:
            with self.assertRaises(BlockingIOError):
                Store(self.root, CFG)
            s.put("a", None, A)
        with self.assertRaises(Corrupt):
            Store(self.root, Layout("tenant2", 4*4096,4096,2,100,50))

    def test_placement_and_generation(self):
        with Store(self.root, CFG) as s:
            for k,data in zip("abcd",[A,B,C,D]):
                self.assertTrue(s.put(k,None,data))
            self.assertEqual((self.root/"seg.000000000001").stat().st_size,8192)
            with s.lease(["a"]) as plan:
                old=plan
            self.assertTrue(s.evict_one())
            self.assertTrue(s.put("x",None,D))
            self.assertEqual(s.rows["x"].slot,0)
            with s.lease(["x"]) as plan:
                with self.assertRaises(KeyError):
                    s.read(old)
                self.assertEqual(s.read(plan),[D])
        with Store(self.root,CFG) as s:
            with s.lease(["x"]) as active:
                with self.assertRaises(KeyError):
                    s.read(plan)
                self.assertEqual(s.read(active),[D])

    def test_leaves_pins_and_pressure(self):
        with Store(self.root, CFG) as s:
            for key,parent in [("r",None),("x","r"),("a","x"),("b","x")]:
                self.assertTrue(s.put(key,parent,A))
            with s.lease(["r","x","a"]) as p, s.lease(["r","x","b"]):
                self.assertFalse(s.put("other",None,B))
                self.assertEqual(s.maintain(),0)
                self.assertEqual(s.pins["x"],2)
                self.assertEqual(s.read(p),[A,A,A])
            self.assertEqual(s.maintain(limit=1),1)
            self.assertNotIn("b",s.rows)
            self.assertEqual(s.maintain(),1)
            self.assertEqual(set(s.rows),{"r","x"})
            self.assertFalse(s.pins)
            self.assertEqual(s.maintain(),0)
            self.assertFalse(s.reclaim)

    def test_ordered_admission(self):
        with Store(self.root,CFG,anonymous_first=1) as s:
            self.assertTrue(s.put("r",None,A))
            self.assertFalse(s.put("r",None,B))
            self.assertFalse(s.put("a","r",B,request="p"))
            self.assertFalse(s.put("a","r",B,request="p"))
            self.assertFalse(s.put("tail","a",C,session=True))
            self.assertTrue(s.put("a","r",B,request="q"))
            self.assertTrue(s.put("tail","a",C,session=True))
            with self.assertRaises(KeyError):
                with s.lease(["r","tail"]):
                    pass
            self.assertFalse(s.pins)
            with self.assertRaises(ValueError):
                s.put("x","r",b"short")

    def test_ttl_branches(self):
        with Store(self.root,CFG,clock=lambda: 99) as s:
            s.put("r",None,A,expires=100)
            s.put("child","r",B)
            s.put("live",None,C)
            s.clock=lambda:101
            with self.assertRaises(KeyError):
                with s.lease(["r","child"]):
                    pass
            self.assertFalse(s.put("deeper","child",D,session=True))
            self.assertTrue(s.evict_one())
            self.assertTrue(s.evict_one())
            self.assertEqual(list(s.rows),["live"])

    def test_corrupt_payload(self):
        with Store(self.root,CFG) as s:
            s.put("r",None,A)
            s.put("child","r",B)
            with s._locate(1)[0].open("r+b") as f:
                f.seek(4096)
                f.write(A)
            with s.lease(["r","child"]) as plan, self.assertRaises(Corrupt):
                s.read(plan)
            with self.assertRaises(RuntimeError):
                s.put("x",None,D)

    def test_full_damaged_wal_fails_closed(self):
        with Store(self.root,CFG) as s:
            s.put("r",None,A)
            s.evict_one()
            s.put("new",None,B)
        path=next(self.root.glob("wal.*"))
        data=bytearray(path.read_bytes())
        data[30]^=1
        path.write_bytes(data)
        with self.assertRaises(Corrupt):
            Store(self.root,CFG)

    def test_broken_snapshot_fails_closed(self):
        with Store(self.root,CFG) as s:
            s.put("k",None,A)
            s.checkpoint()
        path=next(self.root.glob("snap.*"))
        path.write_bytes(path.read_bytes()[:-4])
        with self.assertRaises(Corrupt):
            Store(self.root,CFG)

    def test_two_references_for_whole_tail(self):
        with Store(self.root, CFG, anonymous_first=1) as s:
            chain = list(zip("abcd", [A,B,C,D]))
            self.assertEqual(s.offer(chain, request="req1"), ["a"])
            self.assertEqual(s.offer(chain, request="req1"), [])
            self.assertEqual(s.offer(chain, request="req2"), ["b","c","d"])
            with s.lease("abcd") as p:
                self.assertEqual(s.read(p),[A,B,C,D])
            with s.lease("abcd") as q:
                with self.assertRaises(KeyError):
                    s.read(p)
                self.assertEqual(s.read(q), [A,B,C,D])

    def test_real_stride_and_last_segment_offset(self):
        layout = Layout("geometry")
        data = b"Q" * layout.stride
        with Store(self.root, layout) as s:
            self.assertTrue(s.put("head",None,data))
            # This is a sparse file addressing check only, not a cache fill.
            path, off = s._locate(layout.slots-1)
            self.assertEqual(path.name,"seg.000000026609")
            with path.open("w+b") as f:
                self.assertEqual(os.pwrite(f.fileno(),data,off),len(data))
                os.fdatasync(f.fileno())
                self.assertEqual(os.pread(f.fileno(),len(data),off), data)
            self.assertEqual(path.stat().st_size,221*layout.stride)
        with Store(self.root,layout) as s:
            with s.lease(["head"]) as p:
                self.assertEqual(s.read(p), [data])
            self.assertEqual(len(s.rows),1)

    def test_repeat_churn(self):
        with Store(self.root, CFG) as s:
            for n in range(100):
                self.assertTrue(s.put(str(n),None,A))
                self.assertLessEqual(len(s.rows),CFG.high)
                self.assertEqual(len(s.rows),len(s.used))
                if n%9==0:
                    s.checkpoint()
                if n%11==0:
                    s.maintain()
            valid=set(s.rows)
        with Store(self.root,CFG) as s:
            self.assertEqual(set(s.rows),valid)
            for key in s.rows:
                with s.lease([key]) as plan:
                    self.assertEqual(s.read(plan),[A])
        self.assertLessEqual(sum(p.stat().st_size for p in self.root.glob("seg.*")),CFG.budget)


if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="crash":
        crash(sys.argv[2],sys.argv[3])
    else:
        unittest.main()
