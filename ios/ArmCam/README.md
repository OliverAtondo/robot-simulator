# ArmCam — cámara fija del brazo (iPhone 12 Pro, iOS 17+)

App mínima que convierte el iPhone en una cámara **fija y calibrable** para el brazo: video
1920×1080 de la gran angular trasera, enfoque/exposición/balance bloqueables, y un servidor
HTTP en la red Wi-Fi. La computadora la lee con `arm_ai/vision/armcam.py`.

Una webcam o el iPhone por Continuity Camera siguen funcionando sin esta app (índice de
OpenCV); la app existe porque solo así se puede **bloquear el enfoque y la exposición** y leer
la **matriz intrínseca que reporta iOS**.

## Por qué cada ajuste (nada de magia)

| Ajuste | Por qué |
|---|---|
| Solo `.builtInWideAngleCamera` | Las cámaras "virtuales" de iOS cambian de lente solas; cada lente tiene otra calibración. |
| 1920×1080 fijo, rotación 0 | La calibración vale para UNA resolución y orientación. El video siempre sale en la orientación nativa del sensor, gire como gire el teléfono. |
| Estabilización OFF | Recorta y deforma cada cuadro distinto: rompe la relación píxel ↔ mm. |
| Sin HDR, sin corrección de distorsión, zoom 1.0 | Mismo motivo: la imagen debe ser la geometría cruda de la lente (la distorsión la corrige la calibración). |
| Enfoque bloqueado | Al enfocar, la lente se mueve y la distancia focal (fx, fy) cambia: la calibración deja de valer. |
| Exposición y balance bloqueados | Los umbrales de color (HSV) y la detección de ArUcos no cambian cuando alguien pasa frente a la cámara. |
| Bloqueo guardado | Se guardan los valores exactos (posición del lente, ISO, tiempo, ganancias). Al reabrir la app o tras una llamada se vuelven a aplicar: la calibración sigue valiendo. |
| Matriz intrínseca de iOS | Para comparar con la calibración ChArUco (paso 2). Es una estimación de fábrica sin distorsión: la buena es la calibrada. |

## 1. Instalar (una vez)

1. Instala **Xcode** desde la App Store (~10 GB) y ábrelo una vez para que instale sus componentes.
2. En el iPhone: **Ajustes → Privacidad y seguridad → Modo de desarrollador → activar** (reinicia).
3. Abre el proyecto (ya viene hecho, no necesita XcodeGen):
   ```bash
   open ios/ArmCam/ArmCam.xcodeproj
   ```
   Los `.swift` de `ios/ArmCam/ArmCam/` entran solos al target (carpeta sincronizada de Xcode 16+):
   un archivo nuevo en esa carpeta se compila sin tocar el proyecto.

4. Target **ArmCam → Signing & Capabilities**: ya trae tu Team y un Bundle Identifier único
   (`com.armcam.k4x9q2`). Si usas otra cuenta, cambia los dos ahí.
5. Conecta el iPhone por cable, desbloquéalo y acepta **Confiar en esta computadora**.
   Selecciónalo arriba en Xcode y presiona **Run** (⌘R). Desde la terminal también:
   ```bash
   cd ios/ArmCam
   xcodebuild -project ArmCam.xcodeproj -scheme ArmCam -destination 'platform=iOS,name=<tu iPhone>' -allowProvisioningUpdates build
   ```
   La primera vez: en el iPhone, **Ajustes → General → VPN y administración de dispositivos →
   confiar** en tu certificado.

Con un Apple ID gratuito la app caduca a los **7 días**: vuelve a darle Run desde Xcode.

## 2. Usar

1. Abre la app: pide permiso de cámara y de **red local** (acepta los dos).
2. En pantalla aparece la URL, p. ej. `http://192.168.1.50:8080`. iPhone y Mac en el **mismo Wi-Fi**.
3. Pon el teléfono en su soporte (cenital), encuadra, deja que enfoque y presiona **Bloquear**.
4. Verifica desde la Mac (en la raíz del repo):
   ```bash
   .venv/bin/python scripts/armcam_check.py --url http://192.168.1.50:8080
   .venv/bin/python scripts/armcam_check.py --url http://192.168.1.50:8080 --view   # video en vivo, q sale
   ```
   O abre la URL en el navegador: muestra el video y la lista de endpoints.

La app debe quedar **en primer plano** (iOS apaga la cámara en segundo plano). La pantalla no se
apaga sola. A 30 fps con stream el teléfono se calienta: para calibrar basta 15 fps.

## Endpoints

| Método | Ruta | Respuesta |
|---|---|---|
| GET | `/stream?fps=15&width=1280&quality=0.6` | MJPEG en vivo. Cada cuadro trae `X-Timestamp-Ns`. Un cliente lento pierde cuadros en vez de acumular retraso. |
| GET | `/snapshot?quality=0.95` | JPEG 1920×1080 del **siguiente** cuadro (nunca uno viejo) + headers abajo. |
| GET | `/intrinsics` | JSON con `K` (3×3, fila por fila, en píxeles de la imagen), `fx fy cx cy`, posición del lente. |
| GET | `/status` | JSON: bloqueos, posición del lente, ISO, exposición, fps medido, clientes. |
| POST | `/lock` · `/unlock` | Bloquea (con los valores actuales) / vuelve a automático. |
| POST | `/fps?value=15\|24\|30\|60` | Cambia los fps de la cámara (se recuerda). |
| GET | `/depth` | 501: LiDAR aún no implementado (ver `DepthSource.swift`). |

Headers de `/snapshot`: `X-Timestamp-Ns` (reloj del sistema iOS, ns), `X-Capture-Unix-Ns` (hora
real del cuadro), `X-Lens`, `X-Lens-Position`, `X-Lock` (`locked` / `partial` / `unlocked`),
`X-Focus-Locked`, `X-Exposure-Locked`, `X-WB-Locked`, `X-ISO`, `X-Exposure-S`, `X-Width`,
`X-Height`, `X-FPS`, `X-Intrinsics`.

## Archivos

| Archivo | Qué hace |
|---|---|
| `CameraController.swift` | AVFoundation: formato, bloqueos persistentes, intrínsecos por cuadro. Solo iOS. |
| `FrameHub.swift` | Reparte cada cuadro a snapshots y streams; codifica JPEG fuera del hilo de la cámara. |
| `HTTPServer.swift` | Servidor HTTP/MJPEG sobre Network.framework (sin dependencias). |
| `Routes.swift` | Los endpoints de arriba. |
| `ContentView.swift`, `CameraPreview.swift`, `ArmCamApp.swift` | Pantalla: URL, estado, botones, FPS, vista previa. |
| `DepthSource.swift` | Lugar y plan para la profundidad del LiDAR (no implementado). |

`FrameHub`, `HTTPServer` y `Routes` también compilan en macOS: así se probaron sin iPhone, con una
cámara falsa (todos los endpoints, 3 clientes simultáneos y uno lento).
