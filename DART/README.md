# DART: brazo autónomo (sin MuJoCo)

Todo lo que va a la **DART-MX8M-PLUS**. La cámara ve los objetos y la canasta (YOLO en el NPU) y el brazo se calcula con su modelo en numpy. Mete o saca de la canasta uno de **4 objetos fijos**.

```
python3 brazo.py ver                        # qué ve la cámara (y guarda la foto en snapshots/)
python3 brazo.py meter encendedor           # de la mesa a la canasta
python3 brazo.py sacar "cinta metrica"      # de la canasta a un lugar libre de la mesa
python3 brazo.py meter plumon --dry         # solo planea y revisa, NO mueve nada
python3 brazo.py descanso
```

Nombres de los objetos: `cinta_metrica` (o "cinta", "cinta para medir"), `encendedor`, `plumon` (o "marcador") y `cinta_adhesiva` (o "cinta negra").

## Con clic (la demo)

```
python3 clic.py --dry          # SIEMPRE primero: planea y revisa, no mueve nada
python3 clic.py --speed 4      # de verdad, lento, con la mano en el interruptor de los servos
```
Pantalla completa con la cámara y las cajas de YOLO. **Clic** en un objeto = elegirlo; **clic otra vez o ENTER** = hacerlo
(en la mesa → a la canasta; en la canasta → afuera). ESC cancela, R re-escanea, D descanso, Q sale.
**Mientras se mueve: ESPACIO o ESC = PARO** (deja de mandar puntos; es un paro por software, el interruptor físico manda).
La canasta se busca en cada foto: si YOLO no la ve, no hace nada (nunca usa una posición vieja).

**Dónde poner las cosas** (medido con el planificador):
- **Canasta:** su centro a **180–240 mm de la base**, ±60° (la franja morada en pantalla), mejor con el lado largo
  apuntando hacia la base. Más cerca o más lejos, el brazo no puede bajar dentro de ella.
- **Objetos:** a menos de ~360 mm de la base (más lejos: "fuera de alcance"), **acostados y separados ~5 cm**.
  La cinta métrica acostada no cabe en la pinza (45 mm): ponla de canto.
- Planear tarda 3–25 s en la PC; en la DART, varias veces más (límite: 90 s por plan).

Se corre en el monitor de la DART (no por SSH sin pantalla). Por SSH: `DISPLAY=:0 python3 clic.py --dry` (X11) o
`WAYLAND_DISPLAY=wayland-1 XDG_RUNTIME_DIR=/run/user/$(id -u) python3 clic.py --dry` (Weston).

Instalar en la DART (Debian): usar los paquetes del sistema, **no** `opencv-python-headless` (sin ventanas):
```
sudo apt install python3-numpy python3-opencv python3-serial python3-yaml v4l-utils
python3 -c "import cv2; print(cv2.__version__)"; python3 -c "import cv2; print(cv2.getBuildInformation())" | grep -iE "gtk|qt"
python3 -c "import tflite_runtime.interpreter" ; ls /usr/lib/libvx_delegate.so      # NPU
```
El detector prueba en orden: `objects_int8.tflite` en el NPU → el mismo en CPU → `objects.onnx` (onnxruntime, o OpenCV ≥ 4.8)
→ `objects.pt` → contraste sin nombres. La barra de arriba dice cuál usa; si dice `classic`, ningún modelo cargó (ver la terminal).

## Qué hay en la carpeta

| Carpeta / archivo | Qué es |
|---|---|
| `brazo.py` | El comando principal |
| `dart/kinematics.py` | El brazo en numpy: posición de la punta, esfuerzo por gravedad y conversión a grados de servo. Es **idéntico al gemelo de MuJoCo** (diferencia de 0.0000 mm en 300 poses) |
| `dart/ik.py` | Cinemática inversa: resuelve la pose y prefiere poco esfuerzo, garra casi vertical y servos **lejos de sus topes** |
| `dart/task.py` | Mete y saca objetos: plan de los **dos dedos**, la canasta como obstáculo y cuánto cerrar la pinza |
| `dart/detector.py` | YOLO con cajas orientadas (OBB). Sin modelo, usa la detección por contraste, sin nombre de objeto |
| `dart/motion.py` | Movimiento suave. Revisa cada punto antes de mandar nada |
| `dart/servo.py` | Comunicación serial con el ESP32 + PCA9685 |
| `dart/camera.py`, `dart/workspace.py` | La cámara con su enfoque fijo, y la conversión de píxel a mm |
| `config/` | Calibraciones: servos (centros y multiplicadores), modelo del brazo, cámara, mesa y objetos |
| `models/` | Aquí va el modelo YOLO entrenado (`objects_int8.tflite`) |
| `training/` | Captura de fotos, etiquetado automático y entrenamiento (este último en la laptop) |

## Reglas de seguridad (todas se revisan antes de mover)

- **Esfuerzo:** máximo **9 kg·cm** por motor.
- **Servos:** siempre dentro de sus rangos calibrados.
- **Pinza:** entre **70 y 115**, nunca más allá.
- **Mesa y canasta:** ninguna parte de la garra baja de la mesa ni toca las paredes de la canasta.
- **Dedos:** cada punta cae al menos a **6 mm** de la orilla del objeto. El dedo izquierdo lleva la almohadilla del sensor y necesita **11 mm**.
- **Cuánto cierra:** la pinza cierra al ancho del objeto menos 2–3 mm, no a fondo. Además, el ESP32 la detiene si el sensor de presión pasa de 20.
- **Visión:** la cámara solo **ve los objetos** (antes y después). Nunca corrige a la garra.

## Instalación en la DART

```
git clone <repo> && cd robot-simulator/DART
pip3 install -r requirements.txt      # o los paquetes del BSP de Variscite
sudo apt install v4l-utils            # para fijar el enfoque de la cámara
python3 brazo.py ver
```

La cámara debe estar donde se calibró. **Si la mueves, hay que recalibrar la mesa en la laptop** (`scripts/calibrate_workspace.py table`), luego correr `tools/export_dart_model.py` y copiar `config/` otra vez.

## Entrenar YOLO (en la laptop; la DART es lenta para entrenar)

**¿Con qué ángulos se entrena?** La cámara está fija arriba, así que los objetos solo giran sobre la mesa. Hay que capturar:
- **Todas las rotaciones** (0–360°).
- **Todas las formas en que cada objeto puede quedar apoyado:** acostado, de lado, parado si se para solo.
- **En toda la zona de alcance.**
- **Dentro, medio dentro y fuera de la canasta.**
- **Con distinta luz:** foco prendido, apagado o con la lámpara.

No hace falta fotografiarlos en el aire ni desde otros ángulos de cámara.

1. **Una sesión por objeto**, con solo ese objeto en la mesa. Muévelo y gíralo; se guarda una foto cada 1.5 s:
   ```
   python3 training/capture.py encendedor
   python3 training/capture.py plumon
   python3 training/capture.py cinta_adhesiva
   python3 training/capture.py cinta_metrica
   python3 training/capture.py canasta
   python3 training/capture.py mezcla          # varios a la vez (estas se etiquetan a mano)
   ```
   Para empezar, de **150 a 250 fotos por objeto** está bien.
2. **Etiquetado automático** de las sesiones de un solo objeto. Revisa `training/review/`:
   ```
   python3 training/autolabel.py --review
   ```
3. **Entrenamiento y exportación para el NPU:**
   ```
   python3 training/train.py
   ```
   Deja en `models/` los archivos `objects.pt`, `objects_int8.tflite` (para la DART) y `objects.onnx`.

## Pendiente

- **Medir los 4 objetos y la canasta** y escribir las medidas en `config/objects.yaml` (los valores marcados "medir"). La cinta métrica ya está medida.
- **Probar en la DART cuánto tarda la IK.** En la laptop, planear todo toma ~12 s.
- **Programar el MCP**, para pedirle los objetos por mensaje (después: por ahora, clic).
- **Objetos parados** (encendedor / plumón): desde arriba se confunden. Para la demo, acostados y separados ~5 cm.
