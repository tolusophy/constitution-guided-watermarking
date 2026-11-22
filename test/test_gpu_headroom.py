import contextlib
import io
import pathlib
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
from check_gpu_headroom import wait_for_headroom

GIB = 1024 ** 3


class GPUHeadroomTests(unittest.TestCase):
    def run_check(self, cuda, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return wait_for_headroom(cuda, 80, **kwargs)

    def test_ready_without_waiting(self):
        cuda = Mock()
        cuda.device_count.return_value = 2
        cuda.mem_get_info.return_value = (80 * GIB, 95 * GIB)
        sleep = Mock()
        self.run_check(cuda, sleep=sleep)
        sleep.assert_not_called()
        self.assertEqual([call.args for call in cuda.mem_get_info.call_args_list], [(0,), (1,)])

    def test_waits_until_both_allocated_gpus_have_headroom(self):
        cuda = Mock()
        cuda.device_count.return_value = 2
        cuda.mem_get_info.side_effect = [(90 * GIB, 95 * GIB), (10 * GIB, 95 * GIB),
                                         (90 * GIB, 95 * GIB), (90 * GIB, 95 * GIB)]
        sleep = Mock()
        self.run_check(cuda, clock=Mock(side_effect=[0, 0]), sleep=sleep,
                       timeout_seconds=10, poll_seconds=2)
        sleep.assert_called_once_with(2)

    def test_timeout_refuses_to_load_on_full_gpu(self):
        cuda = Mock()
        cuda.device_count.return_value = 2
        cuda.mem_get_info.return_value = (10 * GIB, 95 * GIB)
        with self.assertRaisesRegex(RuntimeError, "loading was not attempted"):
            self.run_check(cuda, timeout_seconds=0, clock=lambda: 0)

    def test_rejects_wrong_gpu_allocation(self):
        cuda = Mock()
        cuda.device_count.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "Expected 2 allocated GPUs"):
            self.run_check(cuda)
        cuda.mem_get_info.assert_not_called()

    def test_rejects_invalid_polling_settings(self):
        with self.assertRaises(ValueError):
            self.run_check(Mock(), poll_seconds=0)


if __name__ == "__main__":
    unittest.main()
