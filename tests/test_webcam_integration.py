import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import numpy as np

class WebcamIntegrationTest(unittest.TestCase):
    def test_tracking_loop_with_fake_capture_and_detector(self):
        # No camera access and no MLX weights; exercise the actual rendering loop.
        stub=ModuleType('yolo26mlx');stub.YOLO=Mock()
        path=Path(__file__).resolve().parents[1]/'webcam_demo.py'
        with patch.dict(sys.modules,{'yolo26mlx':stub}):
            spec=importlib.util.spec_from_file_location('sentinel_demo_test',path)
            demo=importlib.util.module_from_spec(spec);spec.loader.exec_module(demo)
        detector=Mock()
        def result(score):
            return [SimpleNamespace(boxes=SimpleNamespace(xyxy=np.array([[20,50,70,150]]),
                conf=np.array([score]),cls=np.array([0])))]
        detector.predict.side_effect=[result(.9),result(.2)]
        capture=Mock();capture.isOpened.return_value=True
        capture.read.side_effect=[(True,np.zeros((480,640,3),np.uint8)),
                                  (True,np.zeros((480,640,3),np.uint8)),(False,None)]
        with patch.object(demo,'YOLO',return_value=detector),patch.object(demo.cv2,'VideoCapture',return_value=capture),\
             patch.object(demo.cv2,'namedWindow'),patch.object(demo.cv2,'imshow') as display,\
             patch.object(demo.cv2,'waitKey',return_value=-1),patch.object(demo.cv2,'destroyAllWindows'),\
             patch.object(demo,'render_sidebar',wraps=demo.render_sidebar) as sidebar,\
             patch.object(sys,'argv',['webcam_demo.py','--track']):
            demo.main()
        self.assertEqual(display.call_count,2)
        self.assertEqual(sidebar.call_args.args[3]['STANDING'],1)
        self.assertEqual(detector.predict.call_args.kwargs['conf'],.1)
        capture.release.assert_called_once()

if __name__=='__main__':unittest.main()
