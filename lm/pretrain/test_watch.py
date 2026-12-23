import unittest

from watch import control, stamp


class Lease(unittest.TestCase):
    def setUp(self):
        self.t = {
            "id": "dummy1234",
            "name": "orgu-dense-check-0123456789abcdef",
            "createdAt": "2026-01-01T00:00:00Z",
        }
        self.p = {
            **self.t,
            "status": "RUNNING",
            "locked": False,
            "actions": ["stop"],
            "cost": 3.19,
            "gpu": {"id": "NVIDIA H100 NVL", "count": 1},
            "dataCenterId": "US-KS-2",
            "stopAt": "2026-01-01T00:30:00Z",
        }
        self.elapsed = 0
        self.stopped = 0
        self.launched = False
        self.code = 0
        self.alive = True
        self.failures = 0

    def get(self):
        return self.p

    def stop(self):
        self.stopped += 1
        if self.stopped <= self.failures:
            raise TimeoutError()
        self.p["status"] = "EXITED"

    def launch(self):
        self.launched = True
        return self

    def poll(self):
        return self.code

    def progress(self):
        return self.alive

    def terminate(self):
        self.code = -1

    def sleep(self, n):
        self.elapsed += n

    def execute(self):
        return control(
            self,
            self.t,
            self.launch,
            lambda: stamp(self.t["createdAt"]) + self.elapsed,
            self.sleep,
        )

    def test_success(self):
        self.assertEqual(self.execute(), 0)
        self.assertEqual(self.stopped, 1)

    def test_failure_retry(self):
        self.code = 1
        self.failures = 1
        self.assertEqual(self.execute(), 1)
        self.assertEqual(self.stopped, 2)

    def test_wrong_identity(self):
        self.p["name"] = "unrelated"
        with self.assertRaises(PermissionError):
            self.execute()
        self.assertFalse(self.launched or self.stopped)

    def test_no_deadline(self):
        self.p["stopAt"] = None
        with self.assertRaises(ValueError):
            self.execute()
        self.assertFalse(self.launched)
        self.assertEqual(self.stopped, 1)

    def test_timeout(self):
        self.code = None
        self.assertEqual(self.execute(), 124)
        self.assertEqual(self.elapsed, 1505)

    def test_idle(self):
        self.alive = False
        self.code = None
        self.assertEqual(self.execute(), 124)
        self.assertEqual(self.elapsed, 125)

    def test_budget(self):
        self.p["cost"] = 4.39
        with self.assertRaises(ValueError):
            self.execute()
        self.assertFalse(self.launched)

    def test_stop_unconfirmed(self):
        self.failures = 100
        with self.assertRaisesRegex(RuntimeError, "ALERT"):
            self.execute()

    def test_launch_exception(self):
        def fail():
            raise OSError()

        self.launch = fail
        with self.assertRaises(OSError):
            self.execute()
        self.assertEqual(self.stopped, 1)


if __name__ == "__main__":
    unittest.main()
