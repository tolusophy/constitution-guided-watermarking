import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("binding", Path(__file__).with_name("bind_slurm_gpus.py"))
binding = importlib.util.module_from_spec(spec)
spec.loader.exec_module(binding)


class BindingTests(unittest.TestCase):
    def test_lists_and_ranges(self):
        self.assertEqual(binding.assigned_ids("4,7"), [4, 7])
        self.assertEqual(binding.assigned_ids("6-7"), [6, 7])

    def test_invalid_assignments(self):
        for value in ("", "4", "4,4", "0-7", "7-6", "all", "4,7,8"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                binding.assigned_ids(value)


if __name__ == "__main__":
    unittest.main()
