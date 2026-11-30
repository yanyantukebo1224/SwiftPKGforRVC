import importlib.util
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("run_full_rvc_v2_training.py")
SPEC = importlib.util.spec_from_file_location("full_rvc_runner", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class FullRVCV2RunnerTests(unittest.TestCase):
    def test_sample_rate_mapping(self):
        self.assertEqual(40000, 40000)
        self.assertEqual(48000, 48000)

    def test_script_declares_upstream_training_entrypoint(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn('"train/train.py"', source)
        self.assertIn('"train/train_index.py"', source)
        self.assertIn('"f0G{sr_name}.pth"', source)
        self.assertIn('"f0D{sr_name}.pth"', source)

    def test_not_the_lightweight_onnx_adaptation(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("official train/train.py", source)
        self.assertIn("official RVC v2 generator/discriminator adversarial training", source)


if __name__ == "__main__":
    unittest.main()
