import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
JULIAPKG_JSON = REPO_ROOT / "eidossr" / "juliapkg.json"
DEV_CONFIG_SCRIPT = REPO_ROOT / "eidossr" / "test" / "generate_dev_juliapkg.py"
EIDOSSRCORE_UUID = "8318a2e9-4d1c-4707-8f39-c8f8a823028f"
EIDOSSRCORE_URL = "https://github.com/TAO-MINGYU/EidosSRCore.jl"


class TestJuliaPkgConfig(unittest.TestCase):
    def test_release_config_pins_eidossrcore_commit(self):
        config = json.loads(JULIAPKG_JSON.read_text(encoding="utf-8"))
        package = config["packages"]["EidosSRCore"]

        self.assertEqual(package["uuid"], EIDOSSRCORE_UUID)
        self.assertEqual(package["url"], EIDOSSRCORE_URL)
        self.assertEqual(package["rev"], "9de86fda07c8b3703e2e3ae434876129e67ab2b1")
        self.assertEqual(package["preferences"], {"precompile_float64": False})
        self.assertNotIn("path", package)
        self.assertNotIn("dev", package)

    def test_dev_script_replaces_release_source_with_local_path(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "juliapkg.json"
            config_path.write_text(
                JULIAPKG_JSON.read_text(encoding="utf-8"), encoding="utf-8"
            )
            backend_path = "/workspace/EidosSRCore"

            subprocess.run(
                [
                    sys.executable,
                    str(DEV_CONFIG_SCRIPT),
                    str(config_path),
                    backend_path,
                ],
                check=True,
            )

            package = json.loads(config_path.read_text(encoding="utf-8"))["packages"][
                "EidosSRCore"
            ]

        self.assertEqual(package["uuid"], EIDOSSRCORE_UUID)
        self.assertEqual(package["path"], backend_path)
        self.assertIs(package["dev"], True)
        self.assertEqual(package["preferences"], {"precompile_float64": False})
        self.assertNotIn("url", package)
        self.assertNotIn("rev", package)


if __name__ == "__main__":
    unittest.main()
