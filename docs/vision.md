# Visión con cámara fija: calibración paso a paso

Objetivo: que un píxel de la cámara se convierta en una posición en **milímetros en el marco del
robot**, con precisión de ~1 mm, usando solo una cámara fija (iPhone con la app ArmCam o una webcam).

Todo en **mm y grados**. Configuración: [config/vision.yaml](../config/vision.yaml).

## Marcos de referencia

```
            +X (frente del brazo)                 Vista desde la cámara cenital
             ▲                                    (así se ve en la imagen):
             │
   +Y ◄──────┼  origen = eje de base_yaw,              ▲ +X  (arriba en la imagen)
  (izquierda)│  sobre la mesa                          │
             │                                  +Y ◄───┘
           +Z = hacia arriba (hacia la cámara)
```

| Marco | Origen | Ejes | Dónde se usa |
|---|---|---|---|
| **robot (R)** | eje de giro de la base, **en la superficie de la mesa** | +X al frente (base en su centro), +Y a la izquierda del robot, +Z arriba | todo lo que imprimen y guardan las herramientas |
| **mesa (T)** | = plano Z = 0 del robot | los mismos | objetos apoyados |
| **cámara (C)** | centro óptico | convención OpenCV: +X derecha de la imagen, +Y **abajo**, +Z hacia la escena | `K`, distorsión. Píxel (u, v): u a la derecha, v hacia abajo, (0, 0) arriba a la izquierda |
| **garra (G)** | centro del ArUco de la garra (parte 3) | +X = borde de arriba impreso, +Z saliendo de la cara impresa | seguimiento de la garra |

La pose de la cámara se guarda como robot → cámara: `p_C = R · p_R + t` (mm), en `config/workspace.yaml`.

## Fuente de cámara (iPhone o webcam)

Todas las herramientas aceptan `--source`:

| `--source` | Qué es |
|---|---|
| `armcam` (por defecto) | la app [ArmCam](../ios/ArmCam/README.md) en el iPhone, encontrada sola en el Wi-Fi (Bonjour) |
| `http://192.168.1.214:8080` | la app, por IP |
| `0`, `1`, … | webcam por índice de OpenCV (también el iPhone como Continuity Camera, sin app) |

Con webcam no se puede bloquear el enfoque de forma confiable desde macOS: si la tuya tiene
autoenfoque, la calibración vale mientras el enfoque no cambie.

## Orden de los pasos

### 0. Preparar la cámara (una vez, y cada vez que la muevas)
Teléfono en su soporte (cenital, ~70 cm), app ArmCam abierta, encuadra toda el área de trabajo,
deja que enfoque **en la mesa** y presiona **Bloquear**. Comprueba:
```bash
.venv/bin/python scripts/armcam_check.py --url http://<IP>:8080
```
*Por qué:* al reenfocar, la lente se mueve y la distancia focal cambia; la calibración solo vale
con el mismo enfoque. La exposición bloqueada mantiene estables los colores y los ArUcos.

### 1. Imprimir
```bash
.venv/bin/python scripts/calibrate_intrinsics.py board --paper letter     # print/charuco_letter.pdf
.venv/bin/python scripts/calibrate_workspace.py markers --paper letter    # print/markers_letter.pdf
```
Imprime **al 100 % / Tamaño real**. Mide la regla de 100 mm de cada hoja. Luego mide:
- un cuadro del tablero (debe ser 20 mm; si no, usarás `--square-mm <medido>`),
- el cuadro negro de cada marcador → corrige `size_mm` en `config/vision.yaml` si no coincide.

Pega el tablero **plano y rígido** (cartón grueso o un vidrio). *Por qué:* las esquinas del tablero
son la "regla" de la calibración; un tablero curvo o a otra escala da una cámara equivocada.

### 2. Calibrar la lente → `config/camera.yaml`
```bash
.venv/bin/python scripts/calibrate_intrinsics.py live --auto
```
Mueve el tablero por **toda la imagen** (también esquinas y bordes) y en ~1/3 de las fotos
**inclínalo 30–45°**. Con `--auto` toma la foto sola cuando lo mantienes quieto ~1 s. La pantalla
dice qué falta ("falta cubrir arriba izquierda", "inclina más"). 20–30 fotos, luego ENTER.

- Rechaza fotos borrosas, con pocas esquinas o repetidas.
- Guarda K, distorsión, error RMS y la comparación con la matriz de iOS.
- **Avisa si el RMS > 0.5 px.**

*Por qué:* la distorsión es mayor en las orillas (por eso hay que cubrirlas), y sin inclinación
no se puede separar la distancia focal de la distancia al tablero.

Si guardaste fotos con `capture.py`: `calibrate_intrinsics.py images <carpeta>`.

**Sin impresora: el tablero en la pantalla de la MacBook**
```bash
.venv/bin/python scripts/calibrate_intrinsics.py live --screen --auto
```
El tablero (9×6 cuadros de ~24 mm) se dibuja a pantalla completa con su tamaño físico exacto: en
una MacBook Air de 13.6" la imagen llena los 290.2 mm de ancho de la pantalla. Mide un cuadro con
una regla; si no coincide con lo que imprime el script, sal (Q) y vuelve a correr con
`--square-mm <medido>`. Brillo al máximo. Pon la laptop **sobre la mesa** (o apenas levantada: la
cámara está enfocada a la distancia de la mesa), muévela por toda la imagen y levanta una orilla
con un libro para inclinarla. El estado (esquinas vistas, fotos, qué falta) sale debajo del tablero.
*Por qué funciona:* una pantalla es perfectamente plana y se ilumina sola, que es justo lo que pide
la calibración (y con poca luz es mejor que el papel).

### 3. Pegar los marcadores en la mesa
- **BASE (id 20, 60 mm):** plano en la mesa con su **centro en X = 0, Y = −130 mm** del eje de la base
  (13 cm a la **derecha** del robot, a la altura del eje), con el lado de la rayita hacia el **frente** (+X),
  a escuadra con la dirección del brazo. Si lo pones en otro lado, escribe su posición en
  `markers.base.center_mm`. *Por qué:* es lo único que une la imagen con el robot.
- **MESA (ids 21–24, 50 mm):** planos, repartidos cerca de las esquinas de lo que ve la cámara,
  donde no pasen el brazo ni los objetos. **No hace falta medirlos.** *Por qué:* un solo marcador es
  chico y su giro es impreciso (0.1° ≈ 1 mm a 50 cm); varios marcadores lejanos fijan la orientación
  de la cámara mucho mejor.

### 4. Medir el espacio de trabajo → `config/workspace.yaml`
```bash
.venv/bin/python scripts/calibrate_workspace.py survey
```
Con el marcador BASE como referencia, la cámara mide dónde quedaron los marcadores de la mesa y
su propia pose, en un solo ajuste por mínimos cuadrados. Muestra una imagen donde los contornos
magenta deben caer **exactamente** sobre los marcadores impresos. Guarda la pose, la homografía
píxel → mm del plano de la mesa y la resolución (mm/píxel).

Repite `survey` si mueves algún marcador o si recalibras la lente.

### 4b. Sin impresora: con un plato y la base del robot
```bash
.venv/bin/python scripts/calibrate_workspace.py plates --plate-height <alto del plato en mm>
```
1. Pon el plato (14 cm) en un lugar y presiona ESPACIO. Repite en 5–6 lugares repartidos por la
   imagen (centro y cerca de las esquinas). Si una vez lo pones justo enfrente del brazo, presiona F
   en vez de ESPACIO: sirve para comprobar la dirección. ENTER para seguir.
2. Haz clic en las dos esquinas de la base blanca que **tocan la mesa**, del lado que mira hacia los
   platos (izquierda y luego derecha). Hay lupa y el clic se ajusta solo a la esquina.

*Por qué funciona:* un círculo de tamaño conocido dice a qué distancia está; el mismo plato en
varios lugares da la altura y la inclinación exactas de la mesa bajo la cámara. Las esquinas de la
base dicen dónde está el robot y hacia dónde mira. Precisión esperada: ~1–2 mm (en simulación
0.7 mm promedio). Desventaja: no hay `locate` automático; si mueves la cámara, repítelo.

### 5. En cada arranque
```bash
.venv/bin/python scripts/calibrate_workspace.py locate
```
Vuelve a encontrar la cámara con los marcadores que vea y dice cuánto se movió. Si alguien golpeó
el soporte, se corrige en vez de quedar mal sin aviso.

### 6. Verificar a ojo
```bash
.venv/bin/python scripts/live_grid.py                # cuadrícula en la mesa: 1 cm fina, 5 cm gruesa
.venv/bin/python scripts/live_grid.py --height 40    # a la altura de la cara de arriba de un objeto
```
Pon una regla sobre la mesa: sus marcas de cm deben seguir las líneas finas. El cursor muestra
X, Y en mm y un clic imprime la conversión. Teclas: G cuadrícula, + / − altura, S guardar, Q salir.

## Píxel → robot en tu código

```python
from arm_ai.vision.workspace import Workspace, pixel_to_robot

ws = Workspace.load("config/workspace.yaml", "config/camera.yaml")
x, y, z = ws.pixel_to_robot(u, v, h_obj=35)        # mm, punto a 35 mm sobre la mesa
x, y, z = pixel_to_robot(u, v, h_obj=35)           # igual, carga los archivos por defecto
uv = ws.robot_to_pixel([[150, 0, 0]])              # al revés
```

`h_obj` es la altura del punto que ves en ese píxel. Para un objeto visto desde arriba, es su **cara
de arriba**. *Por qué importa:* un píxel es un rayo. Si un objeto de 40 mm se trata como si
estuviera en la mesa, sale desplazado `40 · d / 700` mm, alejándose del punto bajo la cámara (d es
la distancia a ese punto): ~6 mm a 10 cm de él. La homografía (`ws.homography_to_table`) da lo
mismo que `h_obj = 0` y solo vale para cosas planas.

## Archivos

| Archivo | Qué es |
|---|---|
| `scripts/capture.py` | guarda fotos (tecla o ráfaga) con sus metadatos |
| `scripts/calibrate_intrinsics.py` | tablero PDF + calibración guiada de la lente |
| `scripts/calibrate_workspace.py` | marcadores PDF + `survey` + `locate` |
| `scripts/live_grid.py` | cuadrícula virtual sobre el video |
| `arm_ai/vision/sources.py` | fuente de cámara intercambiable (ArmCam / webcam) |
| `arm_ai/vision/charuco.py` | detección, nitidez, guía de fotos, calibración |
| `arm_ai/vision/workspace.py` | pose de la cámara, `pixel_to_robot`, homografía, cuadrícula |
| `arm_ai/vision/pdf.py` | PDF a tamaño real sin dependencias |
| `tests/test_vision_calib.py` | pruebas con imágenes sintéticas de cámara conocida |

Dependencias: `opencv-python>=4.8`, `numpy`, `pyyaml` (ver `requirements-vision.txt`). Desde
OpenCV 4.7, ArUco/ChArUco viene en el paquete normal: no hace falta `opencv-contrib-python`.
