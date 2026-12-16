#!/usr/bin/env python3
"""Dependency-free format, comparison and native frontend contract checks."""
import argparse
import contextlib
import io
import importlib.util
import json
from pathlib import Path
import runpy
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
spec = importlib.util.spec_from_file_location("snl_writer", ROOT / "tools/compile-sano-lexicon.py")
writer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(writer)
compare = runpy.run_path(str(ROOT / "tools/compare-dumps.py"))
VOCAB_HASH = "8d65b0188b77eafc60751dac42bbac7ab5f5685074af44db91d1877b42dc1d7c"
BINARY = None


class AtomToolsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_strict_array_and_snr(self):
        path = self.root / "values.f32"
        path.write_bytes(struct.pack("<2f", 1, 2))
        self.assertEqual(list(compare["atom_read_values"](path, "f32", 2)), [1, 2])
        with self.assertRaises(ValueError):
            compare["atom_read_values"](path, "f32", 3)
        path.write_bytes(b"123")
        with self.assertRaises(ValueError):
            compare["atom_read_values"](path, "f32")
        for a, b in (([1], []), ([1], [float("nan")]), ([], [])):
            with self.assertRaises(ValueError):
                compare["atom_snr"](a, b)
        self.assertAlmostEqual(compare["atom_snr"]([1, 1], [0.9, 0.9]), 20)

    def test_tensor_catalog(self):
        from atom_common import tensor_shapes
        shapes = tensor_shapes()
        self.assertEqual(len(shapes), 109)
        import math
        self.assertEqual(sum(math.prod(v) for v in shapes.values()), 157202)

    def test_frontend_oracle_records_rejections(self):
        parity = runpy.run_path(str(ROOT / "tools/test_parity.py"))
        record = parity["atom_frontend_record"]
        self.assertEqual(record("a", {"a": 43}), {"phonemes": "a", "ids": [0, 43, 0]})
        rejected = record("a❓", {"a": 43})
        self.assertIsNone(rejected["ids"])
        self.assertEqual(rejected["phonemes"], "a❓")
        self.assertIn("❓", rejected["error"])
        self.assertIsNone(record("a"*511, {"a": 43})["ids"])

    def test_frontend_oracle_uses_upstream_default_with_fallback(self):
        import atom_common
        parity = runpy.run_path(str(ROOT / "tools/test_parity.py"))
        reference = self.root / "reference"
        reference.mkdir()
        (reference / "vocab.json").write_text(json.dumps({"a": 43}))
        texts = self.root / "texts.txt"
        texts.write_text("supported\nunsupported\n")
        output = self.root / "oracle"
        rule = lambda text: ("a", [])
        pos = lambda text: ("a" if text == "supported" else "❓", [])
        modules = {
            "atom_rule_misaki_20261024": SimpleNamespace(make_rule_misaki=lambda: rule),
            "native_mini_text_espeak": SimpleNamespace(make_offline_misaki=lambda: pos,
                _dependency_status=lambda: {}, FrontendUnavailable=RuntimeError),
            # The core constructor omits the fallback used by the default CLI.
            "native_mini_text": SimpleNamespace(),
        }
        stdout = io.StringIO()
        original_path = sys.path[:]
        try:
            with patch.dict(sys.modules, modules), \
                    patch("subprocess.check_output", return_value=atom_common.REFERENCE_REVISION), \
                    patch.object(atom_common, "sha256_file", return_value=atom_common.VOCAB_SHA256), \
                    contextlib.redirect_stdout(stdout):
                status = parity["atom_frontend_oracle"]([
                    "--model-family", "atom", "--atom-frontend-oracle",
                    "--reference-root", str(reference), "--text-file", str(texts),
                    "--work-dir", str(output)])
        finally:
            sys.path[:] = original_path
        self.assertEqual(status, 0)
        saved = json.loads((output / "oracle.json").read_text())
        self.assertEqual(saved["frontend_sources"]["pos"], "native_mini_text_espeak")
        self.assertEqual(saved["cases"][0]["pos"]["ids"], [0, 43, 0])
        self.assertIsNone(saved["cases"][1]["pos"]["ids"])
        self.assertIn("Recorded upstream rejection (continuing)", stdout.getvalue())
        self.assertIn("2 sentences, frontends=rule,pos", stdout.getvalue())
        del saved["frontend_sources"]
        oracle_path = output / "oracle.json"
        oracle_path.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ValueError, "POS must include the upstream eSpeak fallback"):
            parity["atom_frontend_oracle"]([
                "--model-family", "atom", "--atom-frontend-oracle",
                "--oracle-file", str(oracle_path), "--binary", "unused",
                "--atom-lexicon", "unused", "--work-dir", str(output)])

    def test_python310_upstream_hash_compatibility(self):
        import hashlib
        import io
        from atom_common import ensure_hashlib_file_digest
        original = getattr(hashlib, "file_digest", None)
        try:
            if original is not None:
                del hashlib.file_digest
            ensure_hashlib_file_digest()
            data = b"upstream source bytes" * 20000
            self.assertEqual(hashlib.file_digest(io.BytesIO(data), "sha256").hexdigest(),
                             hashlib.sha256(data).hexdigest())
            self.assertEqual(hashlib.file_digest(io.BytesIO(data), hashlib.sha256).digest(),
                             hashlib.sha256(data).digest())
        finally:
            if original is None:
                del hashlib.file_digest
            else:
                hashlib.file_digest = original

    def test_frontend_torch_site_compatibility(self):
        from atom_common import frontend_host_compatibility
        site_root = self.root / "system-site"
        user_root = self.root / "user-site"
        message = ("Torch from another environment refused; "
                   "use the complete chosen G2P environment")

        def upstream_status():
            raise RuntimeError(message)

        module = SimpleNamespace(_dependency_status=upstream_status,
                                 FrontendUnavailable=RuntimeError)
        for root, user_enabled, accepted in (
                (site_root, True, True), (user_root, True, True),
                (self.root / "another-environment", True, False),
                (user_root, False, False)):
            torch = SimpleNamespace(__file__=str(root / "torch" / "__init__.py"),
                __version__="test", cuda=SimpleNamespace(is_initialized=lambda: False))
            with self.subTest(root=root, user_enabled=user_enabled), \
                    patch.dict(sys.modules, {"torch": torch}), \
                    patch("site.getsitepackages", return_value=[str(site_root)]), \
                    patch("site.getusersitepackages", return_value=str(user_root)), \
                    patch("site.ENABLE_USER_SITE", user_enabled), \
                    contextlib.redirect_stdout(io.StringIO()):
                with frontend_host_compatibility(module) as applied:
                    if accepted:
                        status = module._dependency_status()
                        self.assertEqual(status["compatibility"], "current-interpreter-site-packages")
                        self.assertFalse(status["cuda_initialized"])
                        module._dependency_status()
                        self.assertEqual(len(applied), 1)
                    else:
                        with self.assertRaisesRegex(RuntimeError, "outside this interpreter"):
                            module._dependency_status()
                        self.assertEqual(applied, [])
                self.assertIs(module._dependency_status, upstream_status)

        def other_failure():
            raise RuntimeError("unrelated upstream failure")

        module._dependency_status = other_failure
        with self.assertRaisesRegex(RuntimeError, "unrelated upstream failure"):
            with frontend_host_compatibility(module):
                module._dependency_status()
        self.assertIs(module._dependency_status, other_failure)

    def test_existing_snl2_defaults(self):
        path = self.root / "sano.snl"
        writer.write_snl2([("HELLO", b"\x01"), ("hello", b"\x01")], path, "en", "00"*32)
        raw = path.read_bytes()
        self.assertEqual(raw[:4], b"SNL2")
        self.assertEqual(struct.unpack_from("<I", raw, 44)[0], 1)
        with self.assertRaises(ValueError):
            writer.write_snl2([("A", b"\x01"), ("a", b"\x02")], path, "en", "00"*32)

    def fixture(self):
        entries = {
            "g:hello": [50,83,54,156,31], "g:world": [65,156,87,123,54,46],
            "g:cat": [53,156,72,62], "g:test": [62,156,86,61,62],
            "g:wait": [65,156,24,62], "g:city": [61,156,102,62,51],
            "g:box": [44,156,69,53,61], "g:Q": [53,52,156,63], "g:Z": [68,156,51],
            "g:nasa": [56,156,72,61,83], "g:NASA": [56,156,24,61,83],
            "g:to": [62,156,63], "g:apple": [156,72,58,83,54],
            "g:one": [65,156,138,56], "g:hundred": [50,156,138,56,46,123,83,46],
            "g:five": [48,156,25,64], "g:percent": [58,83,123,61,156,86,56,62],
            "g:minus": [55,156,25,56,83,61],
        }
        path = self.root / "atom.alx"
        writer.write_snl2([(k, bytes(v)) for k,v in entries.items()], path, "en", VOCAB_HASH,
                          magic=b"ALX2", key_normalizer=lambda s:s)
        return path

    def native(self, path, text):
        return subprocess.run([BINARY, "--model-family", "atom", "--atom-lexicon", str(path),
                               "-t", text, "--atom-frontend-only"], text=True, capture_output=True)

    def test_native_frontend(self):
        if not BINARY:
            self.skipTest("native binary not supplied")
        path = self.fixture()
        cases = {
            "hello world.": [50,83,54,156,31,16,65,156,87,123,54,46,4],
            "hello, world.": [50,83,54,156,31,3,16,65,156,87,123,54,46,4],
            "cat-test": [53,157,72,62,62,156,86,61,62],
            "101": [65,156,138,56,16,50,156,138,56,46,123,83,46,16,65,156,138,56],
            "5%": [48,156,25,64,16,58,83,123,61,156,86,56,62],
            "-5": [55,156,25,56,83,61,16,48,156,25,64],
            "cats tested waiting cities boxes": [53,156,72,62,61,16,62,156,86,61,62,177,46,16,
                65,156,24,36,102,112,16,61,156,102,62,51,68,16,44,156,69,53,61,177,68],
            "NASA nasa": [56,156,24,61,83,16,56,156,72,61,83],
            "qz": [53,52,157,63,68,156,51],
            "the apple": [81,51,16,156,72,58,83,54],
            "the cat": [81,83,16,53,156,72,62],
            "to apple": [62,135,16,156,72,58,83,54],
            "to cat": [62,83,16,53,156,72,62],
            "the (apple)": [81,51,16,12,156,72,58,83,54,13],
            "Q.Z.": [53,52,157,63,68,156,51],
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                result = self.native(path, text)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual([int(v) for v in result.stdout.split()], [0, *expected, 0])

    def test_reject_wrong_lexicon(self):
        if not BINARY:
            self.skipTest("native binary not supplied")
        path = self.fixture()
        valid = path.read_bytes()
        for raw in (b"SNL2"+valid[4:], b"IVL2"+valid[4:], valid[:12]+bytes(32)+valid[44:], valid[:-1]):
            path.write_bytes(raw)
            self.assertNotEqual(self.native(path, "hello").returncode, 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path)
    args, extra = parser.parse_known_args()
    if args.binary:
        BINARY = str(args.binary.resolve())
    unittest.main(argv=[sys.argv[0], *extra])
