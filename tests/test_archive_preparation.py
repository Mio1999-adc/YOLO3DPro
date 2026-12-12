import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path


class ArchivePreparationTests(unittest.TestCase):
    def test_extract_resume_and_reject_traversal(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/extract_dataset_archive.py'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / 'source.zip'
            with zipfile.ZipFile(archive, 'w') as stream:
                stream.writestr('example/data.txt', 'contents')
            output = root / 'output'
            command = [sys.executable, str(script), '--archive', str(archive), '--output-dir', str(output)]
            subprocess.run(command, check=True, capture_output=True)
            subprocess.run(command, check=True, capture_output=True)
            self.assertEqual((output / 'example/data.txt').read_text(), 'contents')
            with zipfile.ZipFile(archive, 'w') as stream:
                stream.writestr('../escape.txt', 'bad')
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
            self.assertFalse((root / 'escape.txt').exists())


if __name__ == '__main__':
    unittest.main()
