"""Adversarial tests on artificial files only. No live study or network access."""
from pathlib import Path
from tempfile import TemporaryDirectory
import copy
import hashlib
import io
import sys
import tarfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import verify

def checksum(b):
    return hashlib.sha256(b).hexdigest()

class Preservation(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.plan=self.root/"PROTOCOL.md"
        self.log=self.root/"ledger.jsonl"
        self.track=self.root/"PROTOCOL.sha256"
        self.plan.write_bytes(b"question\n")
        self.track.write_text(checksum(self.plan.read_bytes())+"  PROTOCOL.md\n")
        self.log.write_bytes(b'{"nome":"a","quando":"2026-12-29","v":1}\n{"nome":"a","quando":"2026-12-29","v":2}\n')
        self.prior=self.record()
        self.plan.write_bytes(self.plan.read_bytes()+b"answer\n")
        self.track.write_text(self.track.read_text()+checksum(self.plan.read_bytes())+"  PROTOCOL.md\n")
        self.log.write_bytes(self.log.read_bytes()+b'{"nome":"b","quando":"2026-12-29","v":-2}\n')
        self.now=self.record()

    def record(self):
        return dict(protocol=verify.protocol(self.root),ledger=verify.ledger(self.root),
                    fixed=dict(version=1), archives={"first":"stored"},
                    without_original_manifest={"initial":"original"})

    def test_valid_append_and_duplicated_name(self):
        self.now["archives"]["second"]="kept"
        result=verify.extension(self.prior,self.now,self.root)
        self.assertEqual(result,dict(protocol_prefixes=1,archives=1,ledger_lines=2))
        self.assertEqual(self.now["ledger"]["duplicate_names"],{"a":[1,2]})

    def test_revised_or_reordered_log_is_not_an_extension(self):
        a,b,c=self.log.read_bytes().splitlines(keepends=True)
        for attack in [b+a+c,b+c,a+b.replace(b":2",b":3")+c,a]:
            with self.subTest(attack=attack):
                self.log.write_bytes(attack)
                with self.assertRaises(ValueError):
                    verify.extension(self.prior,self.record(),self.root)

    def test_replacing_even_the_new_chain_does_not_change_the_old_checkpoint(self):
        self.plan.write_bytes(b"other\n")
        self.track.write_text(checksum(self.plan.read_bytes())+"  PROTOCOL.md\n")
        with self.assertRaises(ValueError):
            verify.extension(self.prior,self.record(),self.root)

    def test_unrecorded_suffix_and_reversed_chain_fail(self):
        old=self.plan.read_bytes()
        self.plan.write_bytes(old+b"unregistered result\n")
        with self.assertRaises(ValueError):
            self.record()
        self.plan.write_bytes(old)
        self.track.write_text("".join(reversed(self.track.read_text().splitlines(keepends=True))))
        with self.assertRaises(ValueError):
            self.record()

    def test_lost_or_replaced_snapshot(self):
        for field in ["archives","without_original_manifest","fixed"]:
            with self.subTest(field=field):
                bad=copy.deepcopy(self.now)
                bad[field]={"something":"different"}
                with self.assertRaises(ValueError):
                    verify.extension(self.prior,bad,self.root)

    def test_bad_archives_are_not_unpacked(self):
        path=self.root/"demo-freeze.sha256"
        path.write_text(checksum(b"A")+"  file\n")
        cases=[[("file",b"A")],[("file",b"B")],[("file",b"A"),("extra",b"A")],[],
               [("file",b"A"),("file",b"A")],[("../outside",b"A")]]
        for pos,entries in enumerate(cases):
            with tarfile.open(self.root/"demo.tar","w") as tar:
                for name,b in entries:
                    info=tarfile.TarInfo(name)
                    info.size=len(b)
                    tar.addfile(info,io.BytesIO(b))
            if pos==0:
                self.assertEqual(verify.frozen_files(self.root,path)["verified"],1)
            else:
                with self.assertRaises(ValueError):
                    verify.frozen_files(self.root,path)
        self.assertFalse((self.root/"file").exists())

if __name__=="__main__":
    unittest.main()
