import unittest

import numpy as np


class StateStepTests(unittest.TestCase):
    def test_demo_pairs_match(self):
        from read_app_pair import demo

        self.assertEqual(demo(), 0)

    def test_no_sensor_is_rejected(self):
        from dual_sensor.app import final_reading, read_staged

        blank = np.zeros((64, 64, 3), np.uint8)
        answer = final_reading(read_staged(blank, blank, state_hint="no_sensor"), "no_sensor")
        self.assertEqual((answer["status"], answer["state"], answer["h2_stage"]), ("rejected", "no_sensor", None))

    def test_unmeasurable_photo_is_rejected(self):
        from dual_sensor.app import read_staged

        blank = np.full((480, 640, 3), 200, np.uint8)
        self.assertEqual(read_staged(blank, blank)["status"], "rejected")

    def test_rh_only_state_never_reports_dry_band(self):
        from unittest import mock

        import cv2

        from dual_sensor.app import final_reading, read_staged

        initial, reaction = (cv2.imread(f"demo/{name}.png") for name in ("rh_only_initial", "rh_only_reaction"))
        dry = dict(status="ok", rh_band="<45", band="<45", value=32, percent=40.0, automatic_state="initial")
        with mock.patch("dual_sensor.app.state_step.read_rh_only", return_value=dry):
            answer = final_reading(read_staged(initial, reaction))
        self.assertEqual((answer["state"], answer["rh_band"], answer["rh_percent"]), ("H2O_only", "~50", 50.0))
        self.assertEqual(answer["details"]["state_step"]["rh_band_raised_from"], "<45")
        self.assertEqual(answer["details"]["state_step"]["rh_percent_raised_from"], 40.0)

    def test_model_with_changed_source_is_refused(self):
        from dual_sensor.provenance import verify_sources

        with self.assertRaisesRegex(ValueError, "frozen source changed"):
            verify_sources(dict(source_sha256={"dual_sensor/segment.py": "0" * 64}), "test model")
        with self.assertRaisesRegex(ValueError, "no source_sha256"):
            verify_sources({}, "test model")


if __name__ == "__main__":
    unittest.main()
