// Serial → servo bridge for the 6-DOF arm on a NodeMCU-32S (ESP32), servos wired
// DIRECTLY to GPIOs (no PCA9685). Library: "ESP32Servo" (Arduino Library Manager).
// Board in the Arduino IDE: "NodeMCU-32S" (or "ESP32 Dev Module").
//
// WIRING: servo signal → GPIO in PINS[]; servo + → external 5-6 V supply;
//         servo GND, supply GND and ESP32 GND MUST be connected together.
//         Do NOT power the servos from the ESP32's 3V3/5V pins.
//
// The ESP32 RESETS every time the Mac opens the serial port (DTR/RTS → EN). So the sketch
// saves the last pose in flash (NVS, only after the arm has been still for 1 s) and on boot
// re-attaches every servo at THAT pose: opening the port does not make the arm jump.
// With nothing saved yet (first boot after a fresh flash) it boots at REST_DEG, a
// comfortable slightly bent pose. After a real power cut the arm may have dropped: the
// first move back to the saved pose is a jump (one servo at a time).
// HOME_DEG is the zero pose of the simulation (arm straight up, see
// config/servo_calibration.yaml): send H and mount the horns with the arm in that pose.
//
// Serial protocol, 115200 baud, one command per line:
//   J d0 d1 d2 d3 d4 d5   targets in degrees per channel (clamped to 5-175). Silent (sent at 50 Hz
//                         by arm_ai/hardware.py). Fewer values = only the first channels.
//   M <ch> <deg>          move one channel
//   H                     all channels to HOME_DEG (zero pose, arm straight up)
//   R                     all channels to REST_DEG (comfortable low-stress pose)
//   S <deg/s>             max speed (default MAX_SPEED_DEG_S)
//   D                     detach: servos stop receiving pulses (go limp)
//   A                     attach again (at their last position)
//   ?                     report: "POS ... TGT ... SPD ... ATT ..."
// Every command except J answers one line starting with "OK" or "ERR".

#include <ESP32Servo.h>
#include <Preferences.h>

const uint8_t N = 6;
// Index = "channel" in config/servo_calibration.yaml
const char *NAMES[N] = {"base_yaw", "shoulder", "elbow", "wrist_pitch", "wrist_roll", "gripper"};
// Safe GPIOs on the NodeMCU-32S (avoid 0, 2, 5, 12, 15 = boot pins, and 34-39 = input only)
const uint8_t PINS[N] = {17, 18, 19, 21, 22, 23};
// Home = "center" of every joint in servo_calibration.yaml; gripper between open 80 / closed 140
const float HOME_DEG[N] = {90, 90, 90, 70, 90, 70};
// REST = comfortable start pose (command R, and where the arm goes after boot): a soft "Z",
// shoulder 15° forward, elbow 30° back, wrist 25° forward (sim q = 0, 15, -30, 25, 0).
// Model gravity torque 0.4-0.7 kg·cm per pitch servo (~6% of MG996R stall), each one always
// loaded to the same side so the backlash does not jitter; the tip stays above the base.
// Gripper at 90 (almost open: + closes on this arm, open 80 / closed 140, never squeezes).
const float REST_DEG[N] = {90, 75, 120, 95, 90, 90};
// MG996R travel 0-180° with a 5° margin at each end so no servo reaches its internal stop
// (a servo pushing against its stop stalls: ~2.5 A and heat). Keep in sync with min/max
// in config/servo_calibration.yaml.
const float MIN_DEG[N] = {5, 5, 5, 5, 5, 5};
const float MAX_DEG[N] = {175, 175, 175, 175, 175, 175};

const int PULSE_MIN_US = 500;      // same mapping as the Arduino/PCA9685 sketch: 0° = 500 us
const int PULSE_MAX_US = 2500;     //                                           180° = 2500 us
const float MAX_SPEED_DEG_S = 90;  // weak arm with play: slow and smooth
const uint32_t TICK_MS = 10;

Servo servos[N];
float current[N], target[N];
float speed = MAX_SPEED_DEG_S;
bool attachedAll = false;
Preferences prefs;          // NVS: last pose, survives the reset on serial-port open
float saved[N];
uint32_t lastMoveMs = 0;
const uint32_t SAVE_AFTER_STILL_MS = 1000;

bool loadPose() {
  float p[N];
  if (prefs.getBytes("pos", p, sizeof(p)) != sizeof(p)) return false;
  for (uint8_t i = 0; i < N; i++) {
    if (!(p[i] >= MIN_DEG[i] && p[i] <= MAX_DEG[i])) return false;  // also rejects NaN
  }
  for (uint8_t i = 0; i < N; i++) saved[i] = p[i];
  return true;
}

void savePoseIfChanged() {
  bool changed = false;
  for (uint8_t i = 0; i < N; i++) changed |= fabsf(current[i] - saved[i]) > 0.5f;
  if (!changed) return;
  for (uint8_t i = 0; i < N; i++) saved[i] = current[i];
  prefs.putBytes("pos", saved, sizeof(saved));
}
char buf[128];
uint8_t len = 0;

int toMicros(float deg) {
  return PULSE_MIN_US + (int)lroundf((PULSE_MAX_US - PULSE_MIN_US) * deg / 180.0f);
}

float clampDeg(uint8_t ch, float deg) {
  return constrain(deg, MIN_DEG[ch], MAX_DEG[ch]);
}

void attachAll() {
  for (uint8_t i = 0; i < N; i++) {
    if (!servos[i].attached()) {
      servos[i].setPeriodHertz(50);
      servos[i].attach(PINS[i], PULSE_MIN_US, PULSE_MAX_US);
    }
    servos[i].writeMicroseconds(toMicros(current[i]));
    delay(150);  // one at a time: 6 servos starting together can brown out the supply
  }
  attachedAll = true;
}

void detachAll() {
  for (uint8_t i = 0; i < N; i++) servos[i].detach();
  attachedAll = false;
}

void report() {
  Serial.print("OK POS");
  for (uint8_t i = 0; i < N; i++) { Serial.print(' '); Serial.print(current[i], 1); }
  Serial.print(" TGT");
  for (uint8_t i = 0; i < N; i++) { Serial.print(' '); Serial.print(target[i], 1); }
  Serial.print(" SPD "); Serial.print(speed, 0);
  Serial.print(" ATT "); Serial.println(attachedAll ? 1 : 0);
}

void handleLine(char *line) {
  while (*line == ' ') line++;
  char cmd = line[0];
  char *args = line + 1;
  switch (cmd) {
    case 'J': {
      char *tok = strtok(args, " ,");
      for (uint8_t i = 0; i < N && tok; i++, tok = strtok(NULL, " ,")) target[i] = clampDeg(i, atof(tok));
      break;  // silent
    }
    case 'M': {
      char *a = strtok(args, " ,"), *b = strtok(NULL, " ,");
      if (!a || !b) { Serial.println("ERR usage: M <ch> <deg>"); break; }
      int ch = atoi(a);
      if (ch < 0 || ch >= N) { Serial.println("ERR channel"); break; }
      target[ch] = clampDeg(ch, atof(b));
      Serial.printf("OK %s -> %.1f\n", NAMES[ch], target[ch]);
      break;
    }
    case 'H':
      for (uint8_t i = 0; i < N; i++) target[i] = HOME_DEG[i];
      Serial.println("OK home");
      break;
    case 'R':
      for (uint8_t i = 0; i < N; i++) target[i] = REST_DEG[i];
      Serial.println("OK rest");
      break;
    case 'S': {
      float v = atof(args);
      if (v < 1 || v > 600) { Serial.println("ERR speed 1-600 deg/s"); break; }
      speed = v;
      Serial.printf("OK speed %.0f deg/s\n", speed);
      break;
    }
    case 'D':
      detachAll();
      Serial.println("OK detached (servos limp)");
      break;
    case 'A':
      for (uint8_t i = 0; i < N; i++) target[i] = current[i];
      attachAll();
      Serial.println("OK attached");
      break;
    case '?':
      report();
      break;
    case '\0':
      break;
    default:
      Serial.println("ERR commands: J d0..d5 | M ch deg | H | R | S deg/s | D | A | ?");
  }
}

void setup() {
  Serial.begin(115200);
  ESP32PWM::allocateTimer(0);
  ESP32PWM::allocateTimer(1);
  ESP32PWM::allocateTimer(2);
  ESP32PWM::allocateTimer(3);
  // Re-attach where the arm was before the reset (saved pose), or at REST the first time.
  prefs.begin("arm", false);
  bool had = loadPose();
  if (!had) for (uint8_t i = 0; i < N; i++) saved[i] = REST_DEG[i];
  for (uint8_t i = 0; i < N; i++) current[i] = target[i] = saved[i];
  attachAll();
  lastMoveMs = millis();
  Serial.println(had ? "arm bridge ready (ESP32) at saved pose" : "arm bridge ready (ESP32) at rest");
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (len) { buf[len] = '\0'; handleLine(buf); len = 0; }
    } else if (len < sizeof(buf) - 1) {
      buf[len++] = c;
    }
  }
  static uint32_t last = 0;
  uint32_t now = millis();
  if (now - last >= TICK_MS) {
    float step = speed * (now - last) / 1000.0f;
    last = now;
    if (!attachedAll) return;
    bool moving = false;
    for (uint8_t i = 0; i < N; i++) {
      float d = constrain(target[i] - current[i], -step, step);
      if (d != 0) {
        current[i] += d;
        servos[i].writeMicroseconds(toMicros(current[i]));
        moving = true;
      }
    }
    if (moving) lastMoveMs = now;
    else if (now - lastMoveMs >= SAVE_AFTER_STILL_MS) savePoseIfChanged();  // still for 1 s
  }
}
