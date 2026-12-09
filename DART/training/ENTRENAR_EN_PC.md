# Entrenar YOLO en la PC (RTX 5060 Ti, Linux)

Tiempo: ~15–25 min (80 rondas). Las fotos se toman en la laptop (Mac); aquí solo se entrena.

## 1. Una sola vez: instalar
```bash
python3 -m venv ~/yolo && source ~/yolo/bin/activate
# RTX serie 50 necesita PyTorch con CUDA 12.8 o más nuevo
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install ultralytics opencv-python pyyaml
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"   # debe decir True + RTX 5060 Ti
```

## 2. Entrenar (dentro de la carpeta DART)
```bash
source ~/yolo/bin/activate
cd DART
python training/synth.py crops                 # SOLO si hay fotos nuevas en training/raw/ (luego revisar crops_review.jpg)
python training/synth.py make --n 3000         # imágenes de recortar y pegar
python training/train.py --device 0 --batch 32 --workers 8 --epochs 80
```
Al terminar quedan en `models/`:
- `objects.pt` (modelo completo)
- `objects.onnx`
- `objects_int8.tflite` ← el que usa el NPU de la DART

Si la conversión a TFLite falla, el `.pt` ya está guardado: `python -c "from ultralytics import YOLO; YOLO('models/objects.pt').export(format='tflite', int8=True, imgsz=640, data='training/data.yaml')"`.

## 3. Regresar
Sube a Drive la carpeta `models/` y `training/runs/obb/results.csv` (para revisar cómo aprendió).

## Notas
- Si el entrenamiento se corta: `python training/train.py --resume --device 0 --batch 32 --workers 8`
- `training/raw/mezcla/` es el examen con fotos reales: nunca se usa para entrenar.
