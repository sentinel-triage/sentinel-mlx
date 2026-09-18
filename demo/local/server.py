"""Loopback-only posture demo. Images stay in RAM; model files supplied locally."""
import argparse
import io
import json
from pathlib import Path
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'training'/'posture'))
from model import PostureNet, tensor_image


def detect_blood(model, image):
    """Run on the full frame: blood need not overlap a detected person."""
    result = model.predict(image, imgsz=640, conf=.25, iou=.7, rect=False,
                           max_det=300, device='cpu', verbose=False, save=False)[0]
    return [{'box': [float(v) for v in box], 'confidence': float(score)}
            for box, score in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist())]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--data', type=Path)
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--detector', type=Path)
    p.add_argument('--blood', type=Path, help='Public BloodshotNet reference checkpoint')
    a = p.parse_args()
    torch.set_num_threads(2)
    net = PostureNet().eval()
    net.load_state_dict(torch.load(a.checkpoint, map_location='cpu', weights_only=True)['state_dict'])
    detector = None
    if a.detector:
        from ultralytics import YOLO
        detector = YOLO(str(a.detector))
    blood_model = None
    if a.blood:
        from ultralytics import YOLO
        blood_model = YOLO(str(a.blood))
        if len(blood_model.names) != 1 or 'blood' not in str(blood_model.names).lower():
            raise ValueError('Expected the single-class blood detector checkpoint.')
    lock = threading.Lock()
    samples = []
    if a.data:
        manifest = json.loads((a.data/'manifest.json').read_text())
        for c in range(4):
            rows = [r for r in manifest['samples'] if r['split']=='test' and r['class_id']==c][:3]
            for row in rows:
                samples.append({'path': a.data/row['crop'], 'label': c})
    html = Path(__file__).with_name('index.html').read_bytes()
    live_html = Path(__file__).with_name('live.html').read_bytes()
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, data, mime='application/json'):
            self.send_response(code)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers(); self.wfile.write(data)
        def do_GET(self):
            path = urlparse(self.path).path
            if path in ['/', '/live']: return self.reply(200, Path(__file__).with_name('live.html').read_bytes(), 'text/html; charset=utf-8')
            if path == '/photos': return self.reply(200, Path(__file__).with_name('index.html').read_bytes(), 'text/html; charset=utf-8')
            if path == '/health': return self.reply(200, json.dumps({'ready':True,'backend':'PyTorch CPU','parameters':1001380,'blood_enabled':blood_model is not None,'blood_threshold':.25}).encode())
            if path == '/samples':
                return self.reply(200,json.dumps([{'id':i,'label':r['label']} for i,r in enumerate(samples)]).encode())
            if path.startswith('/sample/'):
                try:
                    i=int(path.rsplit('/',1)[1]); assert 0<=i<len(samples)
                    return self.reply(200,samples[i]['path'].read_bytes(),'image/jpeg')
                except (ValueError, AssertionError): pass
            self.reply(404,b'{"error":"Not found"}')
        def do_POST(self):
            if self.path not in ['/predict', '/live-predict']: return self.reply(404,b'{"error":"Not found"}')
            # Only requests from this local page; no cross-origin inference.
            origin = self.headers.get('Origin')
            if origin and origin not in [f'http://localhost:{a.port}', f'http://127.0.0.1:{a.port}']:
                return self.reply(403,b'{"error":"Origin not allowed"}')
            try:
                length=int(self.headers.get('Content-Length',0))
                if not 0 < length <= 12*1024*1024: raise ValueError('Image too large (limit: 12 MB).')
                raw=self.rfile.read(length)
                with Image.open(io.BytesIO(raw)) as opened:
                    if opened.width*opened.height > 24_000_000: raise ValueError('Use an image under 24 megapixels.')
                    image=opened.convert('RGB')
                if self.path == '/live-predict':
                    if detector is None: raise ValueError('Person detector unavailable.')
                    start=time.perf_counter()
                    persons=[]
                    blood=[]
                    with lock,torch.inference_mode():
                        result=detector.predict(image,imgsz=480,classes=[0],conf=.35,max_det=12,device='cpu',verbose=False)[0]
                        for coords, confidence in zip(result.boxes.xyxy.tolist(),result.boxes.conf.tolist()):
                            import math
                            x1,y1,x2,y2=coords
                            box=[max(0,math.floor(x1)),max(0,math.floor(y1)),min(image.width,math.ceil(x2)),min(image.height,math.ceil(y2))]
                            if box[2]<=box[0] or box[3]<=box[1]: continue
                            crop=image.crop(box)
                            scores=net(tensor_image(crop).unsqueeze(0)).softmax(1)[0].tolist()
                            persons.append({'box':box,'scores':scores,'person_confidence':confidence})
                        if blood_model is not None:
                            blood = detect_blood(blood_model, image)
                    return self.reply(200,json.dumps({'persons':persons,'blood':blood,'blood_enabled':blood_model is not None,'milliseconds':(time.perf_counter()-start)*1000,'width':image.width,'height':image.height}).encode())
                inputs=tensor_image(image).unsqueeze(0)
                start=time.perf_counter()
                with lock,torch.inference_mode(): scores=net(inputs).softmax(1)[0].tolist()
                self.reply(200,json.dumps({'scores':scores,'milliseconds':(time.perf_counter()-start)*1000}).encode())
            except (ValueError,OSError,Image.DecompressionBombError) as e:
                self.reply(400,json.dumps({'error':str(e)}).encode())
        def log_message(self, format, *args): pass
    server=ThreadingHTTPServer(('127.0.0.1',a.port),Handler)
    print(f'SENTINEL ready: http://localhost:{a.port}',flush=True)
    server.serve_forever()


if __name__=='__main__':main()
