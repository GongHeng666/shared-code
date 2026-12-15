import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import base_assets


class AssetsTest(unittest.TestCase):
    def test_resume_and_mismatch(self):
        data = b"0123456789abcdef"
        spec = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}

        def reply(req, timeout):
            offset = int(req.get_header("Range")[6:-1])
            stream = io.BytesIO(data[offset : offset + 2])
            stream.status = 206
            stream.headers = {"Content-Range": f"bytes {offset}-15/16"}
            return stream

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(base_assets, "urlopen", reply),
        ):
            path = Path(d) / "params"
            path.with_name("params.part").write_bytes(data[:2])
            self.assertEqual(
                base_assets.fetch(path, spec, "https://example.org/model"),
                spec["sha256"],
            )
            self.assertEqual(path.read_bytes(), data)
            path.write_bytes(data[::-1])
            with self.assertRaises(ValueError):
                base_assets.fetch(path, spec, "https://example.org/model")
            self.assertEqual(path.read_bytes(), data[::-1])


if __name__ == "__main__":
    unittest.main()
