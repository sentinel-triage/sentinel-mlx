import unittest
import numpy as np
from temporal_tracking import PostureClock, TemporalTracker

STANDING = (0, 0, 50, 100)
LYING = (0, 0, 100, 40)

class ClockTests(unittest.TestCase):
    def test_observed_duration_and_transition(self):
        c=PostureClock()
        self.assertEqual(c.update([(1,STANDING,.9)],10)[0].observed_seconds,0)
        self.assertEqual(c.update([(1,STANDING,.9)],10.5)[0].observed_seconds,.5)
        self.assertEqual(c.update([(1,LYING,.9)],11)[0].observed_seconds,0)

    def test_missing_frame_resets_and_does_not_display_stale(self):
        c=PostureClock();c.update([(1,LYING,.9)],0)
        self.assertEqual(c.update([],0.1),[])
        self.assertEqual(c.update([(1,LYING,.9)],0.2)[0].observed_seconds,0)

    def test_capture_stall_and_state_cleanup(self):
        c=PostureClock();c.update([(1,LYING,.9)],0)
        self.assertEqual(c.update([(1,LYING,.9)],2)[0].observed_seconds,0)
        c.update([],5);self.assertEqual(c.states,{})

    def test_invalid_time_rejected(self):
        c=PostureClock();c.update([],1)
        for t in [1,0,float('nan'),float('inf')]:
            with self.assertRaises(ValueError):c.update([],t)

class ByteTrackTests(unittest.TestCase):
    def test_stable_id_and_low_confidence_recovery(self):
        t=TemporalTracker();a=t.update([[0,0,50,100,.9,0]],0)
        b=t.update([[1,0,51,100,.9,0]],.1)
        c=t.update([[2,0,52,100,.2,0]],.2)
        self.assertEqual(len(c),1)
        self.assertEqual(a[0].track_id,b[0].track_id)
        self.assertEqual(b[0].track_id,c[0].track_id)
        self.assertAlmostEqual(c[0].observed_seconds,.2)

    def test_lost_track_is_not_shown_and_duration_restarts(self):
        t=TemporalTracker();a=t.update([[0,0,50,100,.9,0]],0)
        self.assertEqual(t.update([],0.1),[])
        b=t.update([[0,0,50,100,.9,0]],.2)
        self.assertEqual(a[0].track_id,b[0].track_id)
        self.assertEqual(b[0].observed_seconds,0)

    def test_new_low_score_and_invalid_detections_ignored(self):
        t=TemporalTracker()
        self.assertEqual(t.update([[0,0,50,100,.2,0],[0,0,0,0,.9,0],
            [0,0,50,100,.9,1],[0,0,np.nan,100,.9,0]],0),[])

if __name__=='__main__':unittest.main()
