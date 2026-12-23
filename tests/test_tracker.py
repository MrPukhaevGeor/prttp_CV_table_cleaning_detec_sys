import unittest

from main import TableStateTracker, EMPTY_CONFIRM_FRAMES, OCCUPIED_CONFIRM_FRAMES


class TrackerTests(unittest.TestCase):
    def test_short_detection_gap_does_not_change_visual_state(self):
        tracker = TableStateTracker(25)
        for frame in range(OCCUPIED_CONFIRM_FRAMES):
            tracker.update(True, frame)
        self.assertEqual(tracker.state, "occupied")
        self.assertEqual(tracker.update(False, OCCUPIED_CONFIRM_FRAMES), "occupied")
        self.assertEqual(tracker.state, "occupied")

    def test_confirmed_absence_records_empty_transition(self):
        tracker = TableStateTracker(25)
        for frame in range(OCCUPIED_CONFIRM_FRAMES):
            tracker.update(True, frame)
        for i in range(EMPTY_CONFIRM_FRAMES):
            visual_state = tracker.update(False, OCCUPIED_CONFIRM_FRAMES + i)
        self.assertEqual(visual_state, "empty")
        self.assertEqual(tracker.events[-1]["event"], "empty")

if __name__ == "__main__":
    unittest.main()
