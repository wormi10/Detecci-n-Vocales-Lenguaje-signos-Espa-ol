import os
import json
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical
from types import SimpleNamespace
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Cargar modelo entrenado (.keras o .h5)
modelo_keras = os.path.join(BASE_DIR, "modelo_vocales.keras")
modelo_h5 = os.path.join(BASE_DIR, "modelo_vocales.h5")
ruta_modelo = modelo_keras if os.path.exists(modelo_keras) else modelo_h5
print(f"Cargando modelo: {ruta_modelo}")
model = load_model(ruta_modelo)

# Cargar dataset desde .npz si existe; si no, lo reconstruye desde dataset/ con la misma semilla (42)
ruta_npz = os.path.join(BASE_DIR, "datos_evaluacion.npz")
if os.path.exists(ruta_npz):
    datos = np.load(ruta_npz)
    X_train = datos["X_train"]
    X_test = datos["X_test"]
    y_train = datos["y_train"]
    y_test = datos["y_test"]
else:
    print("No se encontró datos_evaluacion.npz; cargando dataset/ con el mismo split (random_state=42)...")
    dataset_dir = os.path.join(BASE_DIR, "dataset")
    clases_dir = sorted([c for c in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, c))])
    X, y = [], []
    for idx, clase in enumerate(clases_dir):
        ruta_clase = os.path.join(dataset_dir, clase)
        for nombre in os.listdir(ruta_clase):
            if nombre.lower().endswith(".png"):
                img = Image.open(os.path.join(ruta_clase, nombre))
                if img.mode in ("RGBA", "LA", "P"):
                    img = img.convert("RGBA")
                    fondo = Image.new("RGBA", img.size, (255, 255, 255, 255))
                    img = Image.alpha_composite(fondo, img)
                img = img.convert("L").resize((28, 28))
                X.append(np.array(img))
                y.append(idx)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_train = np.array(X_train).reshape(-1, 28, 28, 1).astype("float32") / 255.0
    X_test = np.array(X_test).reshape(-1, 28, 28, 1).astype("float32") / 255.0
    y_train = to_categorical(np.array(y_train))
    y_test = to_categorical(np.array(y_test))
    np.savez_compressed(ruta_npz, X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)
    print(f"Guardado {ruta_npz} para próximas ejecuciones.")

# Cargar historial si existe
ruta_hist = os.path.join(BASE_DIR, "historial.json")
history = None
if os.path.exists(ruta_hist):
    with open(ruta_hist, "r") as f:
        history = SimpleNamespace(history=json.load(f))

clases = ["A", "E", "I", "O", "U"]
labels = np.arange(len(clases))

# ==========================================
# 1. SEPARAR ENTRENAMIENTO Y VALIDACIÓN
# ==========================================

n_train = int(len(X_train) * 0.9)

X_train_real = X_train[:n_train]
y_train_real = y_train[:n_train]

X_val = X_train[n_train:]
y_val = y_train[n_train:]

# ==========================================
# 2. EVALUACIÓN GENERAL
# ==========================================

loss_train, acc_train = model.evaluate(
    X_train_real, y_train_real, verbose=0
)

loss_val, acc_val = model.evaluate(
    X_val, y_val, verbose=0
)

loss_test, acc_test = model.evaluate(
    X_test, y_test, verbose=0
)

print("========== RESULTADOS GENERALES ==========")

print(f"Train accuracy:      {acc_train*100:.4f}%")
print(f"Validation accuracy: {acc_val*100:.4f}%")
print(f"Test accuracy:       {acc_test*100:.4f}%")

print()

print(f"Train loss:      {loss_train:.6f}")
print(f"Validation loss: {loss_val:.6f}")
print(f"Test loss:       {loss_test:.6f}")

# ==========================================
# 3. PREDICCIONES
# ==========================================

y_pred_train = np.argmax(
    model.predict(X_train_real, verbose=0), axis=1
)

y_pred_test = np.argmax(
    model.predict(X_test, verbose=0), axis=1
)

# Convertir etiquetas one-hot a índices
y_real_train = np.argmax(y_train_real, axis=1)
y_real_test = np.argmax(y_test, axis=1)

# ==========================================
# 4. MÉTRICAS INDIVIDUALES POR VOCAL
# ==========================================

print("\n========== MÉTRICAS TRAIN ==========\n")

print(classification_report(
    y_real_train,
    y_pred_train,
    labels=labels,
    target_names=clases,
    digits=4,
    zero_division=0
))

print("\n========== MÉTRICAS TEST ==========\n")

print(classification_report(
    y_real_test,
    y_pred_test,
    labels=labels,
    target_names=clases,
    digits=4,
    zero_division=0
))

# ==========================================
# 5. MATRICES DE CONFUSIÓN
# ==========================================

cm_train = confusion_matrix(
    y_real_train, y_pred_train, labels=labels
)

cm_test = confusion_matrix(
    y_real_test, y_pred_test, labels=labels
)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

ConfusionMatrixDisplay(
    confusion_matrix=cm_train,
    display_labels=clases
).plot(
    ax=axes[0],
    cmap="Blues",
    colorbar=False,
    values_format="d"
)

axes[0].set_title("Matriz de confusión - Train")
axes[0].set_xlabel("Letra predicha")
axes[0].set_ylabel("Letra real")

ConfusionMatrixDisplay(
    confusion_matrix=cm_test,
    display_labels=clases
).plot(
    ax=axes[1],
    cmap="Blues",
    colorbar=False,
    values_format="d"
)

axes[1].set_title("Matriz de confusión - Test")
axes[1].set_xlabel("Letra predicha")
axes[1].set_ylabel("Letra real")

plt.tight_layout()
plt.show()

# ==========================================
# 6. MATRICES DE CONFUSIÓN EN PORCENTAJES
# ==========================================

cm_train_norm = confusion_matrix(
    y_real_train,
    y_pred_train,
    labels=labels,
    normalize="true"
) * 100

cm_test_norm = confusion_matrix(
    y_real_test,
    y_pred_test,
    labels=labels,
    normalize="true"
) * 100

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for ax, cm, titulo in [
    (axes[0], cm_train_norm, "Train"),
    (axes[1], cm_test_norm, "Test")
]:
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=clases
    )

    disp.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
        values_format=".2f",
        im_kw={"vmin": 0, "vmax": 100}
    )

    for texto in disp.text_.ravel():
        texto.set_text(texto.get_text() + "%")

    ax.set_title(f"Matriz normalizada - {titulo}")
    ax.set_xlabel("Letra predicha")
    ax.set_ylabel("Letra real")

plt.tight_layout()
plt.show()

# ==========================================
# 7. ACIERTOS Y ERRORES POR VOCAL
# ==========================================

aciertos_train = cm_train_norm.diagonal()
aciertos_test = cm_test_norm.diagonal()

print("\n========== ACIERTOS POR VOCAL ==========\n")

print(f"{'Letra':<8}{'Train':>12}{'Test':>12}{'Errores test':>16}")

for i, letra in enumerate(clases):

    errores = cm_test[i].sum() - cm_test[i, i]

    print(
        f"{letra:<8}"
        f"{aciertos_train[i]:>11.2f}%"
        f"{aciertos_test[i]:>11.2f}%"
        f"{errores:>16}"
    )

print("\nTotal imágenes test:", cm_test.sum())
print("Aciertos:", np.trace(cm_test))
print("Errores:", cm_test.sum() - np.trace(cm_test))

# ==========================================
# 8. COMPARACIÓN GRÁFICA POR VOCAL
# ==========================================

x = np.arange(len(clases))
ancho = 0.35

plt.figure(figsize=(10, 5))

barras_train = plt.bar(
    x - ancho/2,
    aciertos_train,
    ancho,
    label="Train"
)

barras_test = plt.bar(
    x + ancho/2,
    aciertos_test,
    ancho,
    label="Test"
)

plt.bar_label(barras_train, fmt="%.2f%%", padding=3)
plt.bar_label(barras_test, fmt="%.2f%%", padding=3)

plt.xticks(x, clases)
plt.xlabel("Vocal")
plt.ylabel("Porcentaje de aciertos (%)")
plt.title("Comparación de rendimiento por vocal")
plt.ylim(0, 110)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

# ==========================================
# 9. EVOLUCIÓN DEL ENTRENAMIENTO
# ==========================================

if history is not None:
    epocas = range(1, len(history.history["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    axes[0].plot(
        epocas,
        history.history["accuracy"],
        marker="o",
        label="Train"
    )

    axes[0].plot(
        epocas,
        history.history["val_accuracy"],
        marker="o",
        label="Validation"
    )

    axes[0].set_title("Evolución de Accuracy")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_xticks(list(epocas))
    axes[0].legend()
    axes[0].grid()

    # Loss
    axes[1].plot(
        epocas,
        history.history["loss"],
        marker="o",
        label="Train"
    )

    axes[1].plot(
        epocas,
        history.history["val_loss"],
        marker="o",
        label="Validation"
    )

    axes[1].set_title("Evolución de Loss")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Loss")
    axes[1].set_xticks(list(epocas))
    axes[1].legend()
    axes[1].grid()

    plt.tight_layout()
    plt.show()
else:
    print("\nAviso: No existe historial.json en la carpeta (se omitieron las curvas por época).")
