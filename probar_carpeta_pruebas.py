import os
import sys
import glob
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PIL import Image, ImageOps
from tensorflow.keras.models import load_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def elegir_modelo_mas_reciente():
    candidatos = glob.glob(os.path.join(BASE_DIR, "modelo_vocales*.*"))
    candidatos = [p for p in candidatos if p.lower().endswith((".h5", ".keras"))]
    if not candidatos:
        raise FileNotFoundError("No se encontró ningún modelo_vocales en la carpeta.")
    return max(candidatos, key=os.path.getmtime)


MODEL_PATH = (
    (sys.argv[1] if os.path.isabs(sys.argv[1]) else os.path.join(BASE_DIR, sys.argv[1]))
    if len(sys.argv) > 1 else elegir_modelo_mas_reciente()
)
LANDMARKER_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")
PRUEBAS_DIR = os.path.join(BASE_DIR, "Pruebas")
OUT_IMG = os.path.join(PRUEBAS_DIR, "resultado_pruebas.png")

CLASES = ["A", "E", "I", "O", "U"]

print(f"Cargando modelo: {MODEL_PATH}")
model = load_model(MODEL_PATH)

_, H, W, C = model.input_shape
tiene_rescaling = any(l.__class__.__name__ == "Rescaling" for l in model.layers)
print(f"Entrada esperada: {H}x{W}x{C} | Rescaling interno: {tiene_rescaling}")

options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=LANDMARKER_PATH),
    running_mode=vision.RunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.25,
)
detector = vision.HandLandmarker.create_from_options(options)

exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
archivos = sorted([
    f for f in os.listdir(PRUEBAS_DIR)
    if f.lower().endswith(exts) and not f.startswith("resultado_")
])

print(f"\nAnalizando {len(archivos)} imágenes en {PRUEBAS_DIR}...\n")
print(f"{'Archivo':<14} {'Mano':<7} {'Pred':<5} {'Conf':>7}   Probabilidades (A / E / I / O / U)")
print("-" * 82)

resultados = []

for nombre in archivos:
    ruta = os.path.join(PRUEBAS_DIR, nombre)
    pil_img = ImageOps.exif_transpose(Image.open(ruta)).convert("RGB")
    img_rgb = np.array(pil_img)
    h, w = img_rgb.shape[:2]

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    res = detector.detect(mp_image)

    if res.hand_landmarks:
        side = res.handedness[0][0].category_name if res.handedness else "Right"
        mano_ok = side
        lm = res.hand_landmarks[0]
        xs = [p.x * w for p in lm]
        ys = [p.y * h for p in lm]
        pad = int(max(max(xs) - min(xs), max(ys) - min(ys)) * 0.15)
        x1 = int(max(min(xs) - pad, 0))
        y1 = int(max(min(ys) - pad, 0))
        x2 = int(min(max(xs) + pad, w))
        y2 = int(min(max(ys) + pad, h))
        roi_rgb = img_rgb[y1:y2, x1:x2]
    else:
        side = "NO"
        mano_ok = "NO"
        roi_rgb = img_rgb

    pil_roi = Image.fromarray(roi_rgb)
    if C == 3:
        img_proc = ImageOps.pad(pil_roi.convert("RGB"), (W, H), color=(255, 255, 255))
        # Normalización canónica de lateralidad: alinea manos Left con la orientación Right del dataset
        if side == "Left":
            img_proc = ImageOps.mirror(img_proc)
    else:
        img_proc = pil_roi.convert("L").resize((W, H))

    entrada = np.array(img_proc, dtype="float32").reshape(1, H, W, C)
    if C == 1 and not tiene_rescaling:
        entrada = entrada / 255.0

    probs = model(entrada, training=False).numpy()[0]
    idx = int(np.argmax(probs))
    pred = CLASES[idx]
    conf = probs[idx] * 100.0

    probs_str = " / ".join(f"{c}:{p*100:5.1f}%" for c, p in zip(CLASES, probs))
    print(f"{nombre:<14} {mano_ok:<7} {pred:<5} {conf:6.2f}%   {probs_str}")
    resultados.append((nombre, mano_ok, roi_rgb, img_proc, pred, conf))

if resultados:
    n = len(resultados)
    cols = min(3, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols * 2, figsize=(cols * 4.2, rows * 3.0))
    axes = np.atleast_2d(axes)

    for i in range(rows * cols):
        r, c = divmod(i, cols)
        ax_roi = axes[r, c * 2]
        ax_in = axes[r, c * 2 + 1]
        if i < n:
            nombre, mano_ok, roi_rgb, img_proc, pred, conf = resultados[i]
            ax_roi.imshow(roi_rgb)
            ax_roi.set_title(f"{nombre} ({mano_ok})", fontsize=8.5)
            ax_roi.axis("off")

            ax_in.imshow(img_proc, cmap=None if C == 3 else "gray")
            ax_in.set_title(f"Pred: {pred} ({conf:.1f}%)", fontsize=10, fontweight="bold", color="#182B5A")
            ax_in.axis("off")
        else:
            ax_roi.axis("off")
            ax_in.axis("off")

    plt.tight_layout()
    plt.savefig(OUT_IMG, dpi=160)
    plt.close()
    print(f"\nMosaico guardado en: {OUT_IMG}")
