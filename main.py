"""Kaggle GPU worker adapted for ThweModern.py (image + video + ROI)."""
import json, os, shutil, subprocess, sys, time
from pathlib import Path
import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ModuleNotFoundError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics>=8.3"])
    from ultralytics import YOLO

INPUT_ROOT = Path('/kaggle/input')
OUTPUT_ROOT = Path('/kaggle/working')
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
VIDEO_EXTS = {'.mp4', '.avi', '.mov', '.mkv', '.m4v', '.webm'}

def log(s): print(f'[parking] {s}', flush=True)

def load_config():
    cfg = {'conf': .25, 'start_id': 1, 'input_name': None, 'input_kind': 'video',
           'empty_class': 0, 'occupied_class': 1, 'rois': [],
           'imgsz': 416, 'half': True, 'process_every_n_frames': 2}
    for p in INPUT_ROOT.rglob('config.json'):
        try:
            cfg.update(json.loads(p.read_text(encoding='utf-8')))
            log(f'Config: {p}')
            break
        except Exception as e: log(f'Config ignored: {e}')
    return cfg

def find_model():
    candidates = sorted(INPUT_ROOT.rglob('best.pt')) or sorted(INPUT_ROOT.rglob('*.pt'))
    if not candidates: raise FileNotFoundError('No .pt model found in attached Kaggle datasets')
    return candidates[0]

def find_plate_model():
    """Find the separate YOLO license-plate detector in attached Kaggle datasets."""
    candidates = sorted(INPUT_ROOT.rglob("plate_best*.pt"))
    if not candidates:
        raise FileNotFoundError(
            "License plate model not found. Expected a file such as "
            "'plate_best (3).pt' in an attached Kaggle dataset."
        )
    return candidates[0]


_PLATE_MODEL = None
_PLATE_READER = None


def get_plate_reader():
    """Load FastPlateOCR in Kaggle only; install it only when it is missing."""
    global _PLATE_READER
    if _PLATE_READER is not None:
        return _PLATE_READER

    try:
        from fast_plate_ocr import LicensePlateRecognizer
    except ModuleNotFoundError:
        log("fast-plate-ocr is not installed - installing it in Kaggle...")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-q", "fast-plate-ocr[onnx]"
        ])
        from fast_plate_ocr import LicensePlateRecognizer

    _PLATE_READER = LicensePlateRecognizer("cct-s-v2-global-model")
    log("FastPlateOCR initialized")
    return _PLATE_READER


def recognize_license_plate(image, device=0, confidence=0.25):
    """Detect the plate with YOLO, crop it, then read its characters with OCR."""
    global _PLATE_MODEL

    if _PLATE_MODEL is None:
        plate_model_path = find_plate_model()
        log(f"License plate model: {plate_model_path}")
        _PLATE_MODEL = YOLO(str(plate_model_path))

    results = _PLATE_MODEL.predict(
        source=image,
        conf=float(confidence),
        device=device,
        verbose=False,
    )
    if not results or results[0].boxes is None or len(results[0].boxes) == 0:
        return {
            "success": False,
            "plate": None,
            "region": None,
            "yolo_confidence": None,
            "character_probabilities": [],
            "message": "No license plate detected",
            "box": None,
        }

    boxes = results[0].boxes
    best_index = int(boxes.conf.argmax().item())
    x1, y1, x2, y2 = boxes.xyxy[best_index].cpu().numpy().astype(int).tolist()
    height, width = image.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        return {
            "success": False,
            "plate": None,
            "region": None,
            "yolo_confidence": float(boxes.conf[best_index].item()),
            "character_probabilities": [],
            "message": "Invalid license plate crop",
            "box": None,
        }

    plate_crop = image[y1:y2, x1:x2]
    prediction = get_plate_reader().run_one(
        plate_crop,
        return_confidence=True,
    )
    char_probs = getattr(prediction, "char_probs", [])
    if hasattr(char_probs, "tolist"):
        char_probs = char_probs.tolist()

    return {
        "success": True,
        "plate": str(prediction.plate),
        "region": str(getattr(prediction, "region", "") or ""),
        "yolo_confidence": float(boxes.conf[best_index].item()),
        "character_probabilities": char_probs,
        "message": "License plate recognized",
        "box": [int(x1), int(y1), int(x2), int(y2)],
    }


def run_plate_recognition(cfg, device):
  """Process one entrance/exit camera image or video and save outputs."""
  kind = cfg.get("input_kind", "image")
  src_path = find_input(cfg)
  plate_conf = float(cfg.get("plate_conf", 0.25))

  if kind == "image":
    image = cv2.imread(str(src_path))
    if image is None:
      raise RuntimeError(f"Could not read input image: {src_path}")

    log(f"Plate recognition input image: {src_path}")
    result = recognize_license_plate(image, device=device, confidence=plate_conf)

    annotated = image.copy()
    box = result.get("box")
    if box:
      x1, y1, x2, y2 = box
      cv2.rectangle(annotated, (x1, y1), (x2, y2), (40, 200, 80), 3)
      label = result.get("plate") or "Plate detected"
      cv2.putText(
          annotated,
          label,
          (x1, max(25, y1 - 10)),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.8,
          (40, 200, 80),
          2,
          cv2.LINE_AA,
      )

    output_image = OUTPUT_ROOT / "plate_result.jpg"
    if not cv2.imwrite(str(output_image), annotated):
      raise RuntimeError("Could not save annotated plate image")

    payload = {
        **result,
        "input_image": str(src_path),
        "output_image": str(output_image),
    }
    save_json("plate_result.json", payload)
    summary = {
        "status": "complete",
        "task": "plate_recognition",
        "input_kind": "image",
        "device": str(device),
        "source": str(src_path),
        "output_image": str(output_image),
        "plate_detected": bool(result.get("success")),
        "plate": result.get("plate"),
    }
    save_json("summary.json", summary)
    log("PLATE RECOGNITION COMPLETE")
    log(json.dumps(summary, ensure_ascii=False))
    return

  cap = cv2.VideoCapture(str(src_path))
  if not cap.isOpened():
    raise RuntimeError(f"Could not open input video: {src_path}")

  fps = cap.get(cv2.CAP_PROP_FPS)
  fps = fps if 1 <= fps <= 240 else 25.0
  w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
  h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
  output_video = OUTPUT_ROOT / "plate_result.mp4"
  writer = cv2.VideoWriter(
      str(output_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
  )
  if not writer.isOpened():
    cap.release()
    raise RuntimeError("Could not create annotated plate output video")

  stride = max(1, int(cfg.get("process_every_n_frames", 3)))
  best_result = {
      "success": False,
      "plate": None,
      "region": None,
      "yolo_confidence": None,
      "character_probabilities": [],
      "message": "No license plate detected",
      "box": None,
  }
  last_box = None
  last_label = None
  frame_no = 0

  try:
    while True:
      ok, frame = cap.read()
      if not ok:
        break
      if frame_no % stride == 0:
        res = recognize_license_plate(frame, device=device, confidence=plate_conf)
        if res.get("success") and res.get("plate"):
          best_result = res
          last_box = res.get("box")
          last_label = res.get("plate")

      annotated = frame.copy()
      if last_box:
        x1, y1, x2, y2 = last_box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (40, 200, 80), 3)
        cv2.putText(
            annotated,
            last_label or "Plate detected",
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (40, 200, 80),
            2,
            cv2.LINE_AA,
        )
      writer.write(annotated)
      frame_no += 1
  finally:
    cap.release()
    writer.release()

  payload = {
      **best_result,
      "input_video": str(src_path),
      "output_video": str(output_video),
  }
  save_json("plate_result.json", payload)
  summary = {
      "status": "complete",
      "task": "plate_recognition",
      "input_kind": "video",
      "device": str(device),
      "source": str(src_path),
      "output_video": str(output_video),
      "frames_processed": frame_no,
      "plate_detected": bool(best_result.get("success")),
      "plate": best_result.get("plate"),
  }
  save_json("summary.json", summary)
  log("PLATE VIDEO RECOGNITION COMPLETE")
  log(json.dumps(summary, ensure_ascii=False))

def find_input(cfg):
    kind = cfg.get('input_kind', 'video')
    exts = IMAGE_EXTS if kind == 'image' else VIDEO_EXTS
    files = [p for p in INPUT_ROOT.rglob('*') if p.is_file() and p.suffix.lower() in exts]
    wanted = cfg.get('input_name')
    if wanted:
        for p in files:
            if p.name == wanted: return p
    if not files: raise FileNotFoundError(f'No {kind} input found in Kaggle datasets')
    return sorted(files)[0]

def det_box(result, i):
    """Return (x1, y1, x2, y2) for detection *i*.

    The detection box (result.boxes[i].xyxy) is the AUTHORITATIVE geometry.
    Segmentation masks include shadows, wheels and bumper spill, so deriving
    the box from masks.xy produces a box that is wider/offset from the real car
    and makes the ID text land outside the visible outline.
    """
    try:
        x1, y1, x2, y2 = result.boxes[i].xyxy[0].tolist()
        if x2 > x1 and y2 > y1:
            return int(x1), int(y1), int(x2), int(y2)
    except Exception:
        pass
    # Fallback: tight box from the mask polygon.
    masks = getattr(result, 'masks', None)
    if masks is not None and masks.xy is not None and i < len(masks.xy) and len(masks.xy[i]):
        pts = masks.xy[i]
        return int(pts[:,0].min()), int(pts[:,1].min()), int(pts[:,0].max()), int(pts[:,1].max())
    return 0, 0, 0, 0

def roi_arrays(cfg):
    return [np.asarray(poly, dtype=np.int32).reshape((-1,1,2)) for poly in cfg.get('rois', []) if len(poly) >= 3]

def in_rois(x,y,rois):
    return not rois or any(cv2.pointPolygonTest(p,(float(x),float(y)),False) >= 0 for p in rois)

def detections(result, rois):
    found=[]
    if result.boxes is None: return found
    for i, box in enumerate(result.boxes):
        x1,y1,x2,y2=det_box(result,i); cx=(x1+x2)//2; cy=(y1+y2)//2
        if in_rois(cx,cy,rois):
            group=next((j for j,p in enumerate(rois) if cv2.pointPolygonTest(p,(float(cx),float(cy)),False)>=0),0)
            found.append({'idx':i,'cx':cx,'cy':cy,'x1':x1,'y1':y1,'x2':x2,'y2':y2,
                          'cls':int(box.cls[0].item()),'roi_group':group})
    return found

def order_reading(dets):
    if not dets: return []
    hs=sorted(max(1,d['y2']-d['y1']) for d in dets)
    tolerance=max(10.0,hs[len(hs)//2]*.60)
    rows=[]; centers=[]
    for d in sorted(dets,key=lambda z:(z['cy'],z['cx'])):
        if not rows or abs(d['cy']-centers[-1]) > tolerance:
            rows.append([d]); centers.append(float(d['cy']))
        else:
            rows[-1].append(d); centers[-1]=sum(x['cy'] for x in rows[-1])/len(rows[-1])
    return [d for row in rows for d in sorted(row,key=lambda z:(z['cx'],z['cy']))]

class ParkingSlots:
    def __init__(self,start_id,rois,empty_class=0,occupied_class=1):
        self.start_id=start_id; self.rois=rois; self.slots=[]
        self.empty_class=int(empty_class); self.occupied_class=int(occupied_class)
    def update(self,result):
        dets=detections(result,self.rois)
        if not self.slots:
            for d in order_reading(dets):
                self.slots.append({**d,'id':self.start_id}); self.start_id+=1
        # Build one-to-one bay/detection candidates. Previously every detection
        # independently chose its nearest bay, so several detections could
        # overwrite the same slot while neighboring slots stayed stale/empty.
        statuses={s['id']:self.empty_class for s in self.slots}
        matched={s['id']:-1 for s in self.slots}
        candidates=[]
        for di,d in enumerate(dets):
            for si,s in enumerate(self.slots):
                sw=max(1.0,float(s['x2']-s['x1'])); sh=max(1.0,float(s['y2']-s['y1']))
                nd=float(np.hypot((d['cx']-s['cx'])/(sw*.65),
                                  (d['cy']-s['cy'])/(sh*.65)))
                ix=max(0.0,min(float(s['x2']),float(d['x2']))-
                       max(float(s['x1']),float(d['x1'])))
                iy=max(0.0,min(float(s['y2']),float(d['y2']))-
                       max(float(s['y1']),float(d['y1'])))
                overlap=ix*iy/max(1.0,sw*sh)
                if nd<=1.5 or overlap>=.08:
                    candidates.append((max(0.0,nd-min(.75,overlap)),si,di))
        used_slots=set(); used_dets=set()
        for _cost,si,di in sorted(candidates):
            if si in used_slots or di in used_dets: continue
            slot=self.slots[si]; det=dets[di]
            used_slots.add(si); used_dets.add(di)
            statuses[slot['id']]=int(det['cls']); matched[slot['id']]=int(det['idx'])
        output=[]
        for s in self.slots:
            cls=statuses[s['id']]
            output.append({**s,'cls':cls,'idx':matched[s['id']],
                           'status':'EMPTY' if cls==self.empty_class else 'OCCUPIED'})
        return output

def paint_ids(frame, slots, result=None, empty_class=0):
    overlay = frame.copy()
    h_frame, w_frame = frame.shape[:2]  # ဗီဒီယိုတစ်ခုလုံး၏ Resolution (အမြင့်နှင့် အကျယ်) ကို ယူခြင်း

    # 💡 ဗီဒီယို Resolution အလိုက် အလိုအလျောက် ချိန်ညှိပေးမည့် Dynamic Scale (ဘယ်ဗီဒီယိုမဆို ရှင်းလင်းစွာမြင်ရမည်)
    scale = max(0.5, h_frame / 1200.0)
    thickness = max(1, int(scale * 2))

    for s in slots:
        x1, y1, x2, y2 = [int(s[k]) for k in ('x1', 'y1', 'x2', 'y2')]
        empty = int(s['cls']) == int(empty_class)
        fill = (16, 185, 129) if empty else (68, 68, 239)
        border = (5, 150, 105) if empty else (40, 40, 200)
        idx = int(s.get('idx', -1))

        # Draw on the registered bay rectangle, not the per-frame mask contour.
        # The mask changes shape slightly between predictions and makes the
        # live-view box appear to shake; the slot coordinates are fixed.
        if idx >= 0:
            cv2.rectangle(overlay, (x1, y1), (x2, y2), fill, -1)
            cv2.rectangle(frame, (x1, y1), (x2, y2), border, 2)
        else:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (210, 220, 235), 1)

        # ── ID text ────────────────────────────────────────────────────────
        # The label uses the same fixed geometry so it stays still too.
        tx1, ty1, tx2, ty2 = x1, y1, x2, y2

        box_w = max(1, tx2 - tx1)
        box_h = max(1, ty2 - ty1)

        label = str(s['id'])
        # Shrink the font until the label fits inside the box.
        fs = scale
        size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, thickness)[0]
        while fs > 0.20 and (size[0] > box_w - 4 or size[1] > box_h - 4):
            fs -= 0.05
            size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, thickness)[0]

        # Centre horizontally, centre vertically on the box.
        tx = tx1 + max(0, (box_w - size[0]) // 2)
        # NOTE: the baseline must be measured from the box TOP (ty1), not from
        # the box height -- using the height alone put every ID in one band
        # far above its own car.
        ty = ty1 + max(size[1] + 2, (box_h + size[1]) // 2)
        ty = min(ty, ty2 - 2)
        ty = max(ty, ty1 + size[1] + 2)

        # စာသား ရှင်းလင်းစွာပေါ်စေရန် အမည်းရောင် Outline နှင့် အဖြူရောင်စာသား ထပ်ရေးခြင်း
        cv2.putText(frame, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.putText(frame, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), thickness, cv2.LINE_AA)

    return cv2.addWeighted(overlay, .40, frame, .60, 0, frame)
def save_json(name,data): (OUTPUT_ROOT/name).write_text(json.dumps(data,indent=2),encoding='utf-8')

def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    cfg = load_config()

    import torch
    device = 0 if torch.cuda.is_available() else 'cpu'
    log(f'Device: {torch.cuda.get_device_name(0) if device == 0 else "CPU"}')

    task = str(cfg.get("task", "parking_detection")).lower()
    if task in {"plate", "license_plate", "plate_recognition"}:
        run_plate_recognition(cfg, device)
        return

    # Existing parking-space detection path remains the default and is unchanged.
    kind = cfg.get('input_kind', 'video')
    src = find_input(cfg)
    model_path = find_model()
    log(f'Model: {model_path}')
    log(f'Input: {src} ({kind})')
    empty_class = int(cfg.get('empty_class', 0))
    occupied_class = int(cfg.get('occupied_class', 1))
    model = YOLO(str(model_path))
    rois = roi_arrays(cfg)
    tracker=ParkingSlots(int(cfg.get('start_id',1)),rois,empty_class,occupied_class)
    imgsz=max(320,int(cfg.get('imgsz',416)))
    use_half=bool(cfg.get('half',True)) and device!='cpu'
    frame_stride=max(1,int(cfg.get('process_every_n_frames',2)))
    log(f'Inference: imgsz={imgsz}, half={use_half}, process every {frame_stride} frame(s)')
    conf=float(cfg.get('conf',.25)); timeline=[]; previous=None
    if kind=='image':
        frame=cv2.imread(str(src))
        if frame is None: raise RuntimeError('Could not read image')
        result=model.predict(frame,conf=conf,device=device,verbose=False,
                             imgsz=imgsz,half=use_half)[0]
        slots=tracker.update(result)
        annotated=result.plot()
        annotated=paint_ids(frame.copy(),slots,result,empty_class)
        out=OUTPUT_ROOT/'parking_result.jpg'; cv2.imwrite(str(out),annotated)
        save_json('slots.json',tracker.slots)
        save_json('timeline.json',{'fps':1,'total_frames':1,'empty_class':empty_class,'changes':[{'f':0,'occ':sorted(s['id'] for s in slots if s['cls']!=empty_class)}]})
        summary={'status':'complete','input_kind':'image','frames_processed':1,'width':frame.shape[1],'height':frame.shape[0],
                 'slots':len(slots),'conf':conf,'device':str(device),'model':str(model_path),'source':str(src),'output_image':str(out)}
    else:
        cap=cv2.VideoCapture(str(src))
        if not cap.isOpened(): raise RuntimeError(f'Cannot open video: {src}')
        fps=cap.get(cv2.CAP_PROP_FPS); fps=fps if 1<=fps<=240 else 25.0
        w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        out=OUTPUT_ROOT/'parking_result.mp4'
        writer=cv2.VideoWriter(str(out),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
        if not writer.isOpened(): raise RuntimeError('Could not create output video')
        frame_no=0; processed=0; started=time.time(); last_slots=[]
        while True:
            ok,frame=cap.read()
            if not ok: break
            if frame_no % frame_stride == 0 or not last_slots:
                result=model.predict(frame,conf=conf,device=device,verbose=False,
                                     imgsz=imgsz,half=use_half)[0]
                slots=tracker.update(result)
                last_slots=slots
                occupied=sorted(s['id'] for s in slots if s['cls']!=empty_class)
                if occupied!=previous:
                    timeline.append({'f':frame_no,'occ':occupied}); previous=occupied
                annotated=paint_ids(frame.copy(),slots,result,empty_class)
                processed+=1
            else:
                # Reuse the most recent occupancy state on intermediate video
                # frames; never run detection just to redraw unchanged status.
                annotated=paint_ids(frame.copy(),last_slots,None,empty_class)
            writer.write(annotated); frame_no+=1
            if frame_no%100==0: log(f'Processed {frame_no}/{total or "?"} frames')
        cap.release(); writer.release()
        if frame_no==0: raise RuntimeError('No video frames processed')
        if not tracker.slots: raise RuntimeError('No parking slots detected; check model and ROI')
        save_json('timeline.json',{'fps':fps,'total_frames':frame_no,'empty_class':empty_class,'changes':timeline})
        summary={'status':'complete','input_kind':'video','frames_processed':frame_no,'fps':fps,
                 'inference_frames':processed,'imgsz':imgsz,'frame_stride':frame_stride,
                 'elapsed_sec':round(time.time()-started,1),'processing_fps':round(frame_no/max(time.time()-started,.001),2),
                 'width':w,'height':h,'slots':len(tracker.slots),'conf':conf,'device':str(device),
                 'model':str(model_path),'source':str(src),'output_video':str(out)}
        save_json('slots.json',tracker.slots)
    save_json('summary.json',summary); log('PROCESSING COMPLETE'); log(json.dumps(summary))

if __name__=='__main__': main()
