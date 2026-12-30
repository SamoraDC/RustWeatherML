"""Adversarial checks on artificial manifests only. No real labels needed."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify_trial import ARCHIVE, TARGETS, PREFIX, fixed_sources, compare_active

def sha(b):
    return hashlib.sha256(b).hexdigest()

class Inputs(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root=Path(d.name).resolve()
        self.path=self.root/"manifest.json"
        self.data={"origin":ARCHIVE,"inputs":{k:{"sha256":sha(k.encode())} for k in TARGETS}}
        self.pin=self.store()
    def store(self):
        b=json.dumps(self.data,sort_keys=True).encode()
        self.path.write_bytes(b)
        return sha(b)
    def test_exclusive_list(self):
        sources=fixed_sources(self.path,self.pin)
        self.assertEqual(len(sources),23)
        self.assertEqual(sum(name.endswith(".npy") for name in sources),21)
        self.assertTrue(all("/explora_ms/" in name or name.endswith("/s18/joint.npz") for name in sources))
        with self.assertRaises(ValueError):
            fixed_sources(self.path)
    def test_changed_digest(self):
        self.data["inputs"][next(iter(TARGETS))]["sha256"]="0"*64
        self.store()
        with self.assertRaises(ValueError):
            fixed_sources(self.path,self.pin)
    def test_unlisted_source(self):
        self.data["inputs"]["anything.npy"]=self.data["inputs"].pop(next(iter(TARGETS)))
        with self.assertRaises(ValueError):
            fixed_sources(self.path,self.store())
    def test_wrong_origin(self):
        self.data["origin"]="other.tar"
        with self.assertRaises(ValueError):
            fixed_sources(self.path,self.store())
    def test_link_or_traversal(self):
        real=self.root/"original"
        real.write_bytes(b"same")
        (self.root/"sub").mkdir()
        (self.root/"link").symlink_to(real.name)
        for key in ["link","sub/../original"]:
            with self.assertRaises(ValueError):
                compare_active(self.root,{key:sha(b"same")})
    def test_missing_or_modified_teachers(self):
        original={k:sha(k.encode()) for k in PREFIX}
        self.assertEqual(len(original),4)
        for k in original:
            p=self.root/k
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(k.encode())
        compare_active(self.root,original)
        for k in original:
            p=self.root/k
            p.write_bytes(b"other")
            with self.assertRaises(ValueError):compare_active(self.root,original)
            p.unlink()
            with self.assertRaises(ValueError):compare_active(self.root,original)
            p.write_bytes(k.encode())
if __name__=="__main__":
    unittest.main()
