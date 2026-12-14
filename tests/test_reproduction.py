"""Verify that consolidation only shares exact copies and preserves experiment row identity."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from archive.codes import compare_reproduction as compare


class ReproductionTests(unittest.TestCase):
    def setUp(self):
        storage = tempfile.TemporaryDirectory()
        self.addCleanup(storage.cleanup)
        self.root = Path(storage.name)
        self.old = self.root / "old.csv"
        self.new = self.root / "new.csv"

    def test_table_order_and_missing_rows(self):
        self.old.write_text("method,mae\na,2\nb,3\n")
        self.new.write_text("method,mae\nb,4\na,2\n")
        old, new = compare.compare_tables(self.old, self.new)
        self.assertEqual(new[next(iter(old))]["mae"], "2")
        self.new.write_text("method,mae\na,2\n")
        with self.assertRaises(ValueError):
            compare.compare_tables(self.old, self.new)

    def test_share_only_equal_archives_and_repeat_safely(self):
        self.old.write_bytes(b"same")
        self.new.write_bytes(b"diff")
        self.assertEqual(compare.share_prediction(self.old, self.new), 0)
        self.assertEqual(self.new.read_bytes(), b"diff")
        self.new.write_bytes(b"same")
        self.assertEqual(compare.share_prediction(self.old, self.new), 1)
        self.assertTrue(self.old.samefile(self.new))
        self.assertEqual(compare.share_prediction(self.old, self.new), 0)

    def test_shared_table_requires_recorded_digest(self):
        self.old.write_bytes(b"verified")
        with patch.object(compare, "RUNS", self.root), patch.object(
                compare, "shared_tables", return_value={self.new: self.old}):
            with self.assertRaises(FileNotFoundError):
                compare.resolve_table(self.new, {})
            index = {self.new.name: {"sha256": compare.digest(self.old)}}
            self.assertEqual(compare.resolve_table(self.new, index), self.old)
            self.old.write_bytes(b"changed")
            with self.assertRaises(FileNotFoundError):
                compare.resolve_table(self.new, index)
