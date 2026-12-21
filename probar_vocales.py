import os
import sys
import glob
import time
import threading
from collections import deque

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PIL import Image, ImageOps
from tensorflow.keras.models import load_model

# ==================== CONFIGURACIÓN ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def elegir_modelo_mas_reciente():
    candidatos = glob.glob(os.path.join(BASE_DIR, "modelo_vocales*.*"))
    candidatos = [p for p in candidatos if p.lower().endswith((".h5", ".keras"))]
    return max(candidatos, key=os.path.getmtime)


MODEL_PATH = elegir_modelo_mas_reciente()
LANDMARKER_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")

CLASES = ["A", "E", "I", "O", "U"]
WIN_NAME = "Vocales LSE - ROI Dinamico"

model = load_model(MODEL_PATH)
_, H, W, C = model.input_shape
tiene_rescaling = any(l.__class__.__name__ == "Rescaling" for l in model.layers)
print(f"Modelo cargado: {os.path.basename(MODEL_PATH)} | Entrada: {H}x{W}x{C}")

options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=LANDMARKER_PATH),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.30,
    min_hand_presence_confidence=0.30,
    min_tracking_confidence=0.30,
)
detector = vision.HandLandmarker.create_from_options(options)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


class CapturaSinLag:
    """Lee siempre el último frame en segundo plano para eliminar retraso (lag) en Wi-Fi / USB."""

    def __init__(self, source):
        self.cap = cv2.VideoCapture(source)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if isinstance(source, int):
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.ret, self.frame = self.cap.read()
        self.activo = True
        self.lock = threading.Lock()
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()

    def _loop(self):
        while self.activo:
            ret, frm = self.cap.read()
            if ret:
                with self.lock:
                    self.ret, self.frame = ret, frm
            else:
                time.sleep(0.01)

    def read(self):
        with self.lock:
            return self.ret, (self.frame.copy() if self.frame is not None else None)

    def release(self):
        self.activo = False
        self.t.join(timeout=0.5)
        self.cap.release()


def mejorar_iluminacion(frame_bgr):
    """Mejora contraste en cámaras oscuras o a contraluz usando CLAHE en luminancia."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def rotar_frame(frame, pasos_90):
    if pasos_90 == 1:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if pasos_90 == 2:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if pasos_90 == 3:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def ajustar_para_pantalla(frame, max_w=960, max_h=680):
    h, w = frame.shape[:2]
    escala = min(max_w / w, max_h / h, 1.0)
    if escala < 1.0:
        return cv2.resize(frame, (int(w * escala), int(h * escala)), interpolation=cv2.INTER_AREA)
    return frame


cam_source = 0
if len(sys.argv) > 1:
    cam_source = int(sys.argv[1]) if sys.argv[1].isdigit() else sys.argv[1]

cap = CapturaSinLag(cam_source)
cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)

historial = deque(maxlen=6)
box_suave = None  # Suavizado EMA de coordenadas del ROI
ultimo_ts = 0
rotacion = 0
usar_clahe = False

print("Controles: [r] Rotar 90° | [l] Mejorar luz (CLAHE) | [c] Cambiar cámara | [q] Salir")

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        if cv2.waitKey(20) & 0xFF == ord("q"):
            break
        continue

    frame = rotar_frame(frame, rotacion)
    frame = ajustar_para_pantalla(frame)
    if usar_clahe:
        frame = mejorar_iluminacion(frame)

    h, w = frame.shape[:2]
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

    ts = int(time.time() * 1000)
    if ts <= ultimo_ts:
        ts = ultimo_ts + 1
    ultimo_ts = ts

    result = detector.detect_for_video(mp_image, ts)

    if result.hand_landmarks:
        side = result.handedness[0][0].category_name if result.handedness else "Right"
        lm = result.hand_landmarks[0]
        xs = [p.x * w for p in lm]
        ys = [p.y * h for p in lm]
        pad = int(max(max(xs) - min(xs), max(ys) - min(ys)) * 0.15)
        nuevo_box = np.array([
            max(min(xs) - pad, 0),
            max(min(ys) - pad, 0),
            min(max(xs) + pad, w),
            min(max(ys) + pad, h),
        ], dtype="float32")

        # Suavizado exponencial del recorte para evitar temblores
        box_suave = nuevo_box if box_suave is None else (0.65 * nuevo_box + 0.35 * box_suave)
        x1, y1, x2, y2 = box_suave.astype(int)

        if x2 > x1 and y2 > y1:
            pil_roi = Image.fromarray(frame_rgb[y1:y2, x1:x2])
            if C == 3:
                img_proc = ImageOps.pad(pil_roi.convert("RGB"), (W, H), color=(255, 255, 255))
                if side == "Left":
                    img_proc = ImageOps.mirror(img_proc)
            else:
                img_proc = pil_roi.convert("L").resize((W, H))

            entrada = np.array(img_proc, dtype="float32").reshape(1, H, W, C)
            if C == 1 and not tiene_rescaling:
                entrada = entrada / 255.0

            # Inferencia directa (~10x más rápida que model.predict en tiempo real)
            probs = model(entrada, training=False).numpy()[0]
            historial.append(probs)
            probs_m = np.mean(historial, axis=0)

            idx = int(np.argmax(probs_m))
            texto = f"{CLASES[idx]} ({probs_m[idx] * 100:.1f}%)"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, texto, (x1, max(y1 - 10, 30)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    else:
        historial.clear()
        box_suave = None

    estado_luz = "ON" if usar_clahe else "OFF"
    cv2.putText(frame, f"[r]Rotar [l]Luz:{estado_luz} [c]Cam [q]Salir", (12, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    cv2.imshow(WIN_NAME, frame)
    cv2.resizeWindow(WIN_NAME, w, h)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("r"):
        rotacion = (rotacion + 1) % 4
        historial.clear()
        box_suave = None
    elif key == ord("l"):
        usar_clahe = not usar_clahe
        historial.clear()
    elif key == ord("c"):
        cam_source = 1 if cam_source == 0 else 0
        cap.release()
        cap = CapturaSinLag(cam_source)
        historial.clear()
        box_suave = None

cap.release()
cv2.destroyAllWindows()
