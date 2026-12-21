# Detección de Vocales en Lengua de Signos Española (CNN)

Proyecto de Aprendizaje Automático para la identificación de las cinco vocales (**A, E, I, O, U**) de la Lengua de Signos Española (LSE) mediante Redes Neuronales Convolucionales (CNN) y detección dinámica de manos con MediaPipe.

**Autores (4.º GIIROB — EPSA, UPV):**
- Samuel Francisco Vera García
- Alex Sales Palomares
- Oussama Taryous
- Pablo Rodríguez Ballesteros

---

## Estructura del repositorio

- `Trabajo_Lenguaje_de_signos.ipynb` — Notebook principal de carga del dataset, preprocesamiento (`64×64×3` RGB), arquitectura CNN con `BatchNormalization`, entrenamiento y evaluación (`99,83 %` en test).
- `modelo_vocalesv4.h5` — Modelo CNN entrenado listo para inferencia.
- `hand_landmarker.task` — Modelo de detección de puntos clave de mano de MediaPipe.
- `probar_vocales.py` — Reconocimiento en tiempo real por webcam o cámara de móvil (ROI dinámico, normalización de mano izquierda/derecha, captura sin lag y mejora de luz CLAHE).
- `probar_carpeta_pruebas.py` — Evaluación por lotes sobre fotografías reales nuevas en `Pruebas/` (`11 / 12` aciertos, `91,7 %`).
- `trabajo2.py` — Script de evaluación detallada (matrices de confusión, métricas por clase y gráficas comparativas).
- `dataset/` — Conjunto de datos propio (`17.515` imágenes `.png` recortadas por ROI en las carpetas `a/`, `e/`, `i/`, `o/`, `u/`).
- `Pruebas/` — Fotografías reales de validación externa y mosaico de resultados (`resultado_pruebas.png`).
- `Aprendizage_automatico_detección_vocales.pdf` — Memoria técnica del proyecto.

---

## Instalación y ejecución (Python 3.11 recomendado)

```bash
conda create -n cnn_lse python=3.11.9 -y
conda activate cnn_lse
pip install -r requirements.txt
```

### Prueba en tiempo real con cámara
```bash
python probar_vocales.py
```
*(Teclas en ventana: `r` rotar 90° | `l` mejora de iluminación CLAHE | `c` cambiar cámara | `q` salir).*

### Prueba sobre la carpeta `Pruebas/`
```bash
python probar_carpeta_pruebas.py
```
