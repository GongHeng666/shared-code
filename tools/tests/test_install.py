"""Offline checks: isolated homes, download verification and command dispatch."""
import hashlib
import importlib.util
import io
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('install_client', ROOT / 'baidupcs/install_client.py')
client = importlib.util.module_from_spec(spec)
spec.loader.exec_module(client)


class InstallTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='tools check ')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'source with spaces'
        shutil.copytree(ROOT, self.root, ignore=shutil.ignore_patterns('.git', '.private', '__pycache__', 'BaiduPCS-Go'))
        self.home = Path(self.temp.name) / 'home'
        self.home.mkdir()
        self.env = dict(os.environ, HOME=str(self.home), PYTHONDONTWRITEBYTECODE='1')

    def run_shell(self, command):
        return subprocess.run(['bash', '--noprofile', '--norc', '-c', command],
                              cwd=self.root, env=self.env, text=True, capture_output=True)

    def test_source_twice_and_dispatch(self):
        # A checked fixture avoids network access while exercising the real installer.
        fixture = b'#!/bin/sh\nexit 0\n'
        binary = self.root / 'baidupcs/vendor/BaiduPCS-Go'
        binary.write_bytes(fixture)
        script = self.root / 'baidupcs/install_client.py'
        script.write_text(script.read_text().replace(client.BINARY_SHA256, hashlib.sha256(fixture).hexdigest()))
        result = self.run_shell('source ./install.sh && source ./install.sh && tools -h && tools baidupcs -h')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('baidupcs', result.stdout)
        self.assertIn('diagnose', result.stdout)
        self.assertEqual((self.home / '.local/bin/tools').resolve(), self.root / 'tools')
        self.assertEqual((self.home / '.bashrc').read_text().count('export PATH='), 1)
        self.assertFalse((self.root / 'baidupcs/.private').exists())

    def test_existing_command_is_preserved(self):
        target = self.home / '.local/bin/tools'
        target.parent.mkdir(parents=True)
        target.write_text('existing command')
        result = self.run_shell('source ./install.sh')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(target.read_text(), 'existing command')
        self.assertFalse((self.home / '.bashrc').exists())

    def test_invalid_installer_argument(self):
        self.assertNotEqual(self.run_shell('bash install.sh --invalid').returncode, 0)
        self.assertFalse((self.home / '.bashrc').exists())

    def test_unknown_tool_is_failure(self):
        self.assertEqual(self.run_shell('./tools unknown').returncode, 2)

    def test_checked_download_and_reuse(self):
        binary = b'client fixture'
        data = io.BytesIO()
        with zipfile.ZipFile(data, 'w') as package:
            package.writestr(client.MEMBER, binary)
        archive = data.getvalue()
        with patch.object(client, 'ROOT', self.root / 'baidupcs'), \
                patch.object(client, 'ARCHIVE_SHA256', hashlib.sha256(archive).hexdigest()), \
                patch.object(client, 'BINARY_SHA256', hashlib.sha256(binary).hexdigest()), \
                patch.object(client.urllib.request, 'urlopen', return_value=io.BytesIO(archive)) as request:
            client.install()
            client.install()
            self.assertEqual(request.call_count, 1)
        installed = self.root / 'baidupcs/vendor/BaiduPCS-Go'
        self.assertEqual(installed.read_bytes(), binary)
        self.assertTrue(os.access(installed, os.X_OK))

    def test_corrupt_download_does_not_replace_client(self):
        target = self.root / 'baidupcs/vendor/BaiduPCS-Go'
        target.write_bytes(b'previous client')
        with patch.object(client, 'ROOT', self.root / 'baidupcs'), \
                patch.object(client.urllib.request, 'urlopen', return_value=io.BytesIO(b'corrupt')):
            with self.assertRaisesRegex(ValueError, 'SHA256'):
                client.install()
        self.assertEqual(target.read_bytes(), b'previous client')


if __name__ == '__main__':
    unittest.main()
