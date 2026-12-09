// Serial → servo bridge for the 6-DOF arm: NodeMCU-32S (ESP32) + PCA9685 over I2C.
// No PCA library: a small driver over Wire (below) so that
//   - a reset of the ESP32 (every time the Mac opens the port) does NOT restart the PCA: if
//     it is already running at 50 Hz it keeps outputting the same pulses, no glitch;
//   - no I2C read before each pulse (the Adafruit writeMicroseconds reads the prescaler
//     every time; a noisy read gave a wrong pulse); every write is checked and retried;
//   - the 6 pulses are staggered in time, so the servos do not all draw current at once.
// Board in the Arduino IDE: "NodeMCU-32S" (or "ESP32 Dev Module").
//
// WIRING: PCA9685 SDA → GPIO 21, SCL → GPIO 22, VCC → ESP32 3V3, GND → GND (address 0x40).
//         Servos on PCA channels 0-5 (base_yaw, shoulder, elbow, wrist_pitch, wrist_roll,
//         gripper). Servo power on the PCA's V+ terminal from the external 5-6 V supply.
//         Supply GND, PCA GND and ESP32 GND MUST be joined. Never power servos from the ESP32.
//
// The ESP32 RESETS every time the Mac opens the serial port (DTR/RTS → EN). So the sketch
// saves the last pose in flash (NVS, only after the arm has been still for 1 s) and on boot
// re-attaches every servo at THAT pose: opening the port does not make the arm jump.
// With nothing saved yet (first boot after this sketch is flashed) it boots with every
// servo at 90 (= what the calibration sketch leaves). After a real power cut the arm may
// have dropped: the first move back to the saved pose is a jump (one servo at a time).
// HOME_DEG is the zero pose of the simulation (arm straight up, see
// config/servo_calibration.yaml).
//
// Serial protocol, 115200 baud, one command per line:
//   J d0 d1 d2 d3 d4 d5   targets in degrees per channel (clamped to 5-175). Silent (sent at 50 Hz
//                         by arm_ai/hardware.py). Fewer values = only the first channels.
//   M <ch> <deg>          move one channel
//   H                     all channels to HOME_DEG (zero pose, arm straight up)
//   R                     all channels to REST_DEG (comfortable low-stress pose)
//   S <deg/s>             max speed (default MAX_SPEED_DEG_S)
//   D                     detach: PCA outputs off, servos stop receiving pulses (go limp)
//   A                     attach again (at their last position)
//   ?                     report: "POS ... TGT ... SPD ... ATT ... I2CERR ... PCA warm|cold"
//   U                     unlatch the gripper after a pressure stop (see gripGuard)
//   T <0-255>             gripper pressure limit (default 40, saved): the gripper stops CLOSING when the
//                         fingertip pressure sensor reads this much (opening is always allowed)
//   P                     pulse check: needs a jumper from PCA channel 15's SIGNAL pin to
//                         ESP32 GPIO 34. Outputs 1500 us on ch 15 and measures it; if the
//                         PCA oscillator is not 27 MHz every angle is scaled → set OSC_HZ.
// Every command except J answers one line starting with "OK" or "ERR".

#include <Wire.h>
#include <Preferences.h>

#define PIN_SDA 21
#define PIN_SCL 22
#define PIN_PULSE_CHECK 34       // input only; jumper from PCA ch 15 signal (command P)
// Fingertip pressure sensor (homemade: aluminum foil + graphite): 3V3 — sensor — GPIO 32 — 10 kΩ — GND.
// More pressure → lower sensor resistance → higher voltage. NEVER more than 3.3 V on this pin.
#define PIN_PRESSURE 32          // ADC1 (works with Wi-Fi on)
const uint8_t GRIP_CH = 5;       // gripper channel; + closes on this arm
uint8_t pressLimit = 40;         // 0-255: stop closing at this pressure (command T, saved in NVS)
float pressure = 0;              // filtered reading, 0-255
bool gripStopped = false;

// ---------------------------------------------------------------- PCA9685 driver
const uint8_t PCA_ADDR = 0x40;
const float OSC_HZ = 27000000.0f;   // PCA internal oscillator (25-27 MHz chip to chip): tune with P
const float PWM_HZ = 50.0f;
const uint8_t PRESCALE = (uint8_t)(OSC_HZ / (4096.0f * PWM_HZ) + 0.5f) - 1;  // 131 at 27 MHz
const uint8_t REG_MODE1 = 0x00, REG_MODE2 = 0x01, REG_LED0 = 0x06, REG_PRESCALE = 0xFE;
const uint8_t MODE1_SLEEP = 0x10, MODE1_AI = 0x20, MODE1_RESTART = 0x80;
const uint8_t CHECK_CH = 15;
uint32_t i2cErrors = 0;
bool pcaWasWarm = false;

bool pcaWrite(uint8_t reg, const uint8_t *data, uint8_t n) {
  for (uint8_t attempt = 0; attempt < 3; attempt++) {
    Wire.beginTransmission(PCA_ADDR);
    Wire.write(reg);
    Wire.write(data, n);
    if (Wire.endTransmission() == 0) return true;
    i2cErrors++;
  }
  return false;
}

bool pcaWrite8(uint8_t reg, uint8_t v) { return pcaWrite(reg, &v, 1); }

int pcaRead8(uint8_t reg) {
  Wire.beginTransmission(PCA_ADDR);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) { i2cErrors++; return -1; }
  if (Wire.requestFrom(PCA_ADDR, (uint8_t)1) != 1) { i2cErrors++; return -1; }
  return Wire.read();
}

// Already configured by a previous boot (the PCA keeps running while the ESP32 resets)?
// A single noisy I2C read used to make a running PCA look "cold": the cold init then turned
// every output off for a moment and the shoulder dropped. Now: up to 5 tries.
bool pcaRunning() {
  for (uint8_t k = 0; k < 5; k++) {
    int m1 = pcaRead8(REG_MODE1), pre = pcaRead8(REG_PRESCALE);
    if (m1 >= 0 && pre >= 0) return pre == PRESCALE && !(m1 & MODE1_SLEEP) && (m1 & MODE1_AI);
    delay(3);
  }
  return false;
}

void pcaColdInit() {
  pcaWrite8(REG_MODE1, MODE1_SLEEP | MODE1_AI); // oscillator off (needed to set the prescaler)
  pcaWrite8(REG_PRESCALE, PRESCALE);
  pcaWrite8(REG_MODE2, 0x04);                  // totem-pole outputs
}

// Wake the oscillator AFTER every channel's pulse is programmed: all servos get the right
// pulse at the same instant, none is left without signal while the others are attached.
void pcaWake() {
  pcaWrite8(REG_MODE1, MODE1_AI);
  delay(1);
  pcaWrite8(REG_MODE1, MODE1_AI | MODE1_RESTART);
}

// Ticks last written to each channel (0xFFFF = unknown / off): a write that would not change
// the pulse is skipped. One tick ≈ 0.44°, so a slow ramp repeats the same value often, and
// every I2C transaction skipped is less bus traffic exposed to servo noise.
uint16_t sentTicks[16] = {0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF,
                          0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF};

// Pulse of `us` microseconds on channel ch. Each channel starts its pulse at a different
// time inside the 20 ms period (ch * 600 ticks ≈ 2.9 ms apart) to spread the current peaks.
void pcaPulse(uint8_t ch, float us, bool force = false) {
  uint16_t ticks = (uint16_t)lroundf(us * OSC_HZ / ((PRESCALE + 1) * 1e6f));
  if (!force && sentTicks[ch] == ticks) return;
  uint16_t on = (ch < 6 ? ch * 600 : 0), off = (on + ticks) & 0x0FFF;
  uint8_t d[4] = {(uint8_t)on, (uint8_t)(on >> 8), (uint8_t)off, (uint8_t)(off >> 8)};
  sentTicks[ch] = pcaWrite(REG_LED0 + 4 * ch, d, 4) ? ticks : 0xFFFF;  // failed: retry next tick
}

// Read back what the PCA is REALLY outputting on channel ch (µs), -1 if off / read error.
float pcaReadPulseUs(uint8_t ch) {
  Wire.beginTransmission(PCA_ADDR);
  Wire.write(REG_LED0 + 4 * ch);
  if (Wire.endTransmission(false) != 0 || Wire.requestFrom(PCA_ADDR, (uint8_t)4) != 4) { i2cErrors++; return -1; }
  uint16_t on = Wire.read(); on |= (uint16_t)Wire.read() << 8;
  uint16_t off = Wire.read(); off |= (uint16_t)Wire.read() << 8;
  if (off & 0x1000) return -1;                 // full off
  uint16_t ticks = (off - on) & 0x0FFF;
  return ticks * (PRESCALE + 1) * 1e6f / OSC_HZ;
}

// Readback watchdog: a write corrupted by noise used to stay in the PCA (unchanged values are
// not rewritten) and that servo got a wrong pulse until it moved again. Every tick ONE channel
// is read back and compared with what it should output; a mismatch is rewritten and counted.
uint32_t pcaFixes = 0;
uint8_t verifyCh = 0;

void pcaVerifyNext(const float *deg, int (*toUs)(float)) {
  uint8_t ch = verifyCh;
  verifyCh = (verifyCh + 1) % 6;
  Wire.beginTransmission(PCA_ADDR);
  Wire.write(REG_LED0 + 4 * ch);
  if (Wire.endTransmission(false) != 0 || Wire.requestFrom(PCA_ADDR, (uint8_t)4) != 4) { i2cErrors++; return; }
  uint16_t on = Wire.read(); on |= (uint16_t)Wire.read() << 8;
  uint16_t off = Wire.read(); off |= (uint16_t)Wire.read() << 8;
  uint16_t ticks = (uint16_t)lroundf(toUs(deg[ch]) * OSC_HZ / ((PRESCALE + 1) * 1e6f));
  uint16_t want_on = ch * 600, want_off = (want_on + ticks) & 0x0FFF;
  if (on != want_on || off != want_off) {
    pcaFixes++;
    pcaPulse(ch, toUs(deg[ch]), true);
  }
}

void pcaOff(uint8_t ch) {
  uint8_t d[4] = {0, 0, 0, 0x10};              // FULL_OFF bit: no pulses (servo limp)
  pcaWrite(REG_LED0 + 4 * ch, d, 4);
  sentTicks[ch] = 0xFFFF;
}

const uint8_t N = 6;
// Index = "channel" in config/servo_calibration.yaml
const char *NAMES[N] = {"base_yaw", "shoulder", "elbow", "wrist_pitch", "wrist_roll", "gripper"};
const uint8_t PCA_CH[N] = {0, 1, 2, 3, 4, 5};  // PCA9685 output of each channel
// Home = "center" of every joint in servo_calibration.yaml; gripper between open 80 / closed 140
const float HOME_DEG[N] = {90, 90, 90, 61, 90, 90};  // arm straight (wrist horn moved 2 teeth: straight at ~61)
// REST = comfortable pose (command R): a soft "Z", shoulder 15° forward, elbow 30° back,
// wrist 25° forward (sim q = 0, 15, -30, 25, 0). Model gravity torque 0.4-0.7 kg·cm per pitch
// servo (~6% of MG996R stall), each one always loaded to the same side so the backlash does
// not jitter. Gripper at 90 (almost open: + closes on this arm, never squeezes).
const float REST_DEG[N] = {90, 105, 120, 86, 90, 90};  // shoulder + = forward (re-measured 2026-11-29)
const float FIRST_BOOT_DEG[N] = {90, 90, 90, 90, 90, 90};
// MG996R travel 0-180° with a 5° margin at each end so no servo reaches its internal stop
// (a servo pushing against its stop stalls: ~2.5 A and heat). Keep in sync with min/max
// in config/servo_calibration.yaml.
const float MIN_DEG[N] = {5, 5, 5, 5, 5, 70};
// Gripper (ch 5): its mechanical limits, measured 2026-12-04 with the fingertip sensor fitted:
// 70 = fully open, 115 = fully closed. Outside them the servo forces against a stop (140 broke it).
const float MAX_DEG[N] = {175, 175, 175, 175, 175, 115};

const int PULSE_MIN_US = 500;      // 0° = 500 us, 90° = 1500 us, 180° = 2500 us
const int PULSE_MAX_US = 2500;
const float MAX_SPEED_DEG_S = 90;  // weak arm with play: slow and smooth
const uint32_t TICK_MS = 10;

float current[N], target[N];
float speed = MAX_SPEED_DEG_S;
bool attachedAll = false;
Preferences prefs;          // NVS: last pose, survives the reset on serial-port open
float saved[N];
uint32_t lastMoveMs = 0;
const uint32_t SAVE_AFTER_STILL_MS = 1000;
char buf[128];
uint8_t len = 0;

bool loadPose() {
  float p[N];
  if (prefs.getBytes("pos", p, sizeof(p)) != sizeof(p)) return false;
  for (uint8_t i = 0; i < N; i++) {
    if (!(p[i] >= 0 && p[i] <= 180)) return false;  // garbage / NaN only
  }
  // A saved value outside today's limits (e.g. a gripper at 140 before the 110 cap) is clamped,
  // NOT a reason to throw the whole pose away (that would make every servo jump to 90).
  for (uint8_t i = 0; i < N; i++) saved[i] = constrain(p[i], MIN_DEG[i], MAX_DEG[i]);
  return true;
}

void savePoseIfChanged() {
  bool changed = false;
  for (uint8_t i = 0; i < N; i++) changed |= fabsf(current[i] - saved[i]) > 0.5f;
  if (!changed) return;
  for (uint8_t i = 0; i < N; i++) saved[i] = current[i];
  prefs.putBytes("pos", saved, sizeof(saved));
}

int toMicros(float deg) {
  return PULSE_MIN_US + (int)lroundf((PULSE_MAX_US - PULSE_MIN_US) * deg / 180.0f);
}

void writeServo(uint8_t i, bool force = false) { pcaPulse(PCA_CH[i], toMicros(current[i]), force); }

float clampDeg(uint8_t ch, float deg) {
  return constrain(deg, MIN_DEG[ch], MAX_DEG[ch]);
}

// stagger: true = one servo every 150 ms (servos were limp: avoids a supply brown-out);
// false = all at once (the PCA was already holding them there, nothing moves).
void attachAll(bool stagger = true) {
  for (uint8_t i = 0; i < N; i++) {
    writeServo(i, true);   // always write: after boot / detach the cache does not match the PCA
    if (stagger) delay(150);
  }
  attachedAll = true;
}

void detachAll() {
  for (uint8_t i = 0; i < N; i++) pcaOff(PCA_CH[i]);
  attachedAll = false;
}

// Command P: measure what the PCA really outputs (jumper PCA ch 15 signal → GPIO 34).
void pulseCheck() {
  pinMode(PIN_PULSE_CHECK, INPUT);
  pcaPulse(CHECK_CH, 1500);
  delay(60);
  float hi = 0, lo = 0;
  uint8_t ok = 0;
  for (uint8_t k = 0; k < 10; k++) {
    unsigned long h = pulseIn(PIN_PULSE_CHECK, HIGH, 50000), l = pulseIn(PIN_PULSE_CHECK, LOW, 50000);
    if (h && l) { hi += h; lo += l; ok++; }
  }
  pcaOff(CHECK_CH);
  if (!ok) { Serial.println("ERR no pulse on GPIO 34 (jumper from PCA channel 15 signal pin?)"); return; }
  hi /= ok; lo /= ok;
  // pulse scales with 1/oscillator: real oscillator = OSC_HZ * 1500 / measured
  Serial.printf("OK PULSE %.1f us (want 1500)  PERIOD %.0f us (want 20000)  OSC_HZ should be %.0f\n",
                hi, hi + lo, OSC_HZ * 1500.0f / hi);
}

// 12-bit ADC (0-4095) → 0-255, light low-pass filter (servo noise on the wires)
void readPressure() {
  float raw = analogRead(PIN_PRESSURE) / 16.0f;
  pressure = 0.7f * pressure + 0.3f * raw;
}

// EMERGENCY LATCH (2 gripper servos broke while closing). Checked on EVERY loop pass with the
// RAW, unfiltered reading: the first sample above pressLimit — even a noise spike — stops the
// gripper, backs it off 1° (no extra squeeze, still holding) and LATCHES: it never closes again until the
// command U (or a reset of the ESP32). Opening is always allowed.
bool gripLatched = false;

int pressMax = 0;                              // highest RAW sample since boot (diagnostics: noise)

void gripGuard() {
  int raw = analogRead(PIN_PRESSURE) >> 4;     // 0-255, no filter: immediate
  if (raw > pressMax) pressMax = raw;
  if (raw > pressLimit && !gripLatched) {
    gripLatched = true;
    current[GRIP_CH] = constrain(current[GRIP_CH] - 1, MIN_DEG[GRIP_CH], MAX_DEG[GRIP_CH]);   // back off 1°: no extra squeeze, still touching
    target[GRIP_CH] = current[GRIP_CH];
    if (attachedAll) writeServo(GRIP_CH, true);
    Serial.printf("GRIP LATCHED: pressure %d > %d, gripper backed off to %.1f deg\n", raw, pressLimit, current[GRIP_CH]);
  }
  if (gripLatched && target[GRIP_CH] > current[GRIP_CH]) target[GRIP_CH] = current[GRIP_CH];   // no closing
  gripStopped = gripLatched;
}

void report() {
  Serial.print("OK POS");
  for (uint8_t i = 0; i < N; i++) { Serial.print(' '); Serial.print(current[i], 1); }
  Serial.print(" TGT");
  for (uint8_t i = 0; i < N; i++) { Serial.print(' '); Serial.print(target[i], 1); }
  Serial.print(" SPD "); Serial.print(speed, 0);
  Serial.print(" ATT "); Serial.print(attachedAll ? 1 : 0);
  Serial.print(" I2CERR "); Serial.print(i2cErrors);
  Serial.print(" PCA");   // degrees the PCA is really outputting (read back from its registers)
  for (uint8_t i = 0; i < N; i++) {
    float us = pcaReadPulseUs(PCA_CH[i]);
    Serial.print(' ');
    if (us < 0) Serial.print("off");
    else Serial.print((us - PULSE_MIN_US) * 180.0f / (PULSE_MAX_US - PULSE_MIN_US), 1);
  }
  Serial.print(pcaWasWarm ? " PCA warm" : " PCA cold");
  Serial.printf(" PRES %.0f PMAX %d LIM %d GRIP %d FIX %lu\n", pressure, pressMax, pressLimit, gripStopped ? 1 : 0,
                (unsigned long)pcaFixes);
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
    case 'T': {
      int v = atoi(args);
      if (v < 1 || v > 255) { Serial.println("ERR pressure limit 1-255"); break; }
      pressLimit = v;
      prefs.putUChar("plim", pressLimit);        // survives the reset on every port open
      Serial.printf("OK pressure limit %d (saved)\n", pressLimit);
      break;
    }
    case 'U':
      gripLatched = false;
      gripStopped = false;
      Serial.println("OK gripper unlatched");
      break;
    case 'P':
      pulseCheck();
      break;
    case '\0':
      break;
    default:
      Serial.println("ERR commands: J d0..d5 | M ch deg | H | R | S deg/s | T limit | U | D | A | P | ?");
  }
}

void setup() {
  Serial.begin(115200);
  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(100000);   // 100 kHz: slower but more tolerant of servo noise on the wires
  analogReadResolution(12);
  analogSetPinAttenuation(PIN_PRESSURE, ADC_11db);   // full 0-3.3 V range
  for (int i = 0; i < 20; i++) readPressure();
  // If the PCA is already running at 50 Hz (only the ESP32 was reset), leave it alone: it
  // keeps holding the servos while we boot. Otherwise configure it from scratch.
  pcaWasWarm = pcaRunning();
  // Re-attach where the arm was before the reset (saved pose), or all at 90 the first time.
  // Namespace "arm_pca": ignores the pose saved by the old GPIO sketch (other shoulder sense).
  prefs.begin("arm_pca", false);
  pressLimit = prefs.getUChar("plim", 40);
  bool had = loadPose();
  if (!had) for (uint8_t i = 0; i < N; i++) saved[i] = FIRST_BOOT_DEG[i];
  for (uint8_t i = 0; i < N; i++) current[i] = target[i] = clampDeg(i, saved[i]);
  if (pcaWasWarm) {
    attachAll(false);      // the PCA kept holding the servos through the ESP32 reset
  } else {
    pcaColdInit();         // asleep: program every pulse first...
    attachAll(false);
    pcaWake();             // ...then start all outputs together (no servo left limp)
  }
  lastMoveMs = millis();
  Serial.println(had ? "arm bridge ready (ESP32+PCA9685) at saved pose" : "arm bridge ready (ESP32+PCA9685) at 90");
}

void loop() {
  gripGuard();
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
    readPressure();                 // filtered value: only for the '?' report
    gripGuard();
    if (!attachedAll) return;
    bool moving = false;
    for (uint8_t i = 0; i < N; i++) {
      if (i == GRIP_CH) gripGuard();   // one more raw check just before the gripper moves
      float d = constrain(target[i] - current[i], -step, step);
      if (d != 0) {
        current[i] += d;
        writeServo(i);
        moving = true;
      }
    }
    pcaVerifyNext(current, toMicros);
    if (moving) lastMoveMs = now;
    else if (now - lastMoveMs >= SAVE_AFTER_STILL_MS) savePoseIfChanged();  // still for 1 s
  }
}
