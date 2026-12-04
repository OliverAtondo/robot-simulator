// Servo calibration for the 6-DOF arm: ESP32 (NodeMCU-32S) + PCA9685 over I2C.
// Library: "Adafruit PWM Servo Driver Library" (Arduino Library Manager).
//
// WIRING: PCA9685 SDA → GPIO 21, SCL → GPIO 22, VCC → ESP32 3V3, GND → GND.
//         Servos on PCA channels 0-5 (A = base_yaw ... F = gripper), servo power on the
//         PCA's V+ terminal from the external 5-6 V supply. All grounds joined.
//
// Serial Monitor: 115200 baud, any line ending. Commands (upper or lower case):
//   A B C D E F   select a servo (A = base_yaw ... F = gripper). Stops any movement.
//   +             selected servo starts moving +1° every 2 s (keeps going until S)
//   -             selected servo starts moving -1° every 2 s (keeps going until S)
//   S             STOP: no more movement, every servo holds where it is
//   ?             print the angle of every servo
// Every servo starts at 90°. Each step prints the angle: write down which way it moves.

#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>

#define PIN_SDA 21
#define PIN_SCL 22

Adafruit_PWMServoDriver pca = Adafruit_PWMServoDriver(0x40);

const uint8_t N = 6;
const char *NAMES[N] = {"base_yaw", "shoulder", "elbow", "wrist_pitch", "wrist_roll", "gripper"};
const uint8_t CHANNELS[N] = {0, 1, 2, 3, 4, 5};          // PCA9685 channel of each servo
const float START_DEG = 90;
const float MIN_DEG = 5, MAX_DEG = 175;                  // MG996R: 5° away from its stops
const int PULSE_MIN_US = 500, PULSE_MAX_US = 2500;       // 0° = 500 us, 90° = 1500 us, 180° = 2500 us
const uint32_t STEP_MS = 2000;                           // one step every 2 seconds
const float STEP_DEG = 1;

float angle[N];
int8_t selected = -1;   // -1 = none
int8_t dir = 0;         // +1, -1 or 0 (stopped)
uint32_t lastStep = 0;

int toMicros(float deg) {
  return PULSE_MIN_US + (int)lroundf((PULSE_MAX_US - PULSE_MIN_US) * deg / 180.0f);
}

void writeServo(uint8_t i) { pca.writeMicroseconds(CHANNELS[i], toMicros(angle[i])); }

void printAll() {
  for (uint8_t i = 0; i < N; i++) {
    Serial.printf("%c %-11s %5.1f%s\n", 'A' + i, NAMES[i], angle[i], i == selected ? "  <" : "");
  }
}

void stopAll(const char *why) {
  dir = 0;
  Serial.printf("STOP (%s)\n", why);
}

void setup() {
  Serial.begin(115200);
  Wire.begin(PIN_SDA, PIN_SCL);
  pca.begin();
  pca.setOscillatorFrequency(27000000);  // if 180° commanded is not 180° real, tune this
  pca.setPWMFreq(50);
  delay(10);
  for (uint8_t i = 0; i < N; i++) {
    angle[i] = START_DEG;
    writeServo(i);
    delay(150);  // one at a time: avoids a supply brown-out
  }
  Serial.println("Calibration ready (PCA9685). A-F select, + / - move 1 deg every 2 s, S stop, ? angles");
  printAll();
}

void loop() {
  while (Serial.available()) {
    char c = toupper(Serial.read());
    if (c >= 'A' && c < 'A' + N) {
      if (dir) stopAll("new servo selected");
      selected = c - 'A';
      Serial.printf("Selected %c = %s at %.1f deg\n", c, NAMES[selected], angle[selected]);
    } else if (c == '+' || c == '-') {
      if (selected < 0) { Serial.println("Select a servo first (A-F)"); continue; }
      dir = (c == '+') ? 1 : -1;
      lastStep = millis() - STEP_MS;  // first step right away
      Serial.printf("%s moving %c1 deg every 2 s (S to stop)\n", NAMES[selected], c);
    } else if (c == 'S') {
      stopAll("S");
      printAll();
    } else if (c == '?') {
      printAll();
    }
    // newlines, spaces and anything else are ignored
  }

  if (dir != 0 && millis() - lastStep >= STEP_MS) {
    lastStep = millis();
    float next = angle[selected] + dir * STEP_DEG;
    if (next < MIN_DEG || next > MAX_DEG) {
      stopAll(next < MIN_DEG ? "reached min 5" : "reached max 175");
      return;
    }
    angle[selected] = next;
    writeServo(selected);
    Serial.printf("%c %s = %.1f\n", 'A' + selected, NAMES[selected], angle[selected]);
  }
}
