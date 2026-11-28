// Servo calibration for the 6-DOF arm (NodeMCU-32S / ESP32, library "ESP32Servo").
// Same pins, rest pose and 5-175° limits as hardware/esp32_servo_bridge.
//
// Serial Monitor: 115200 baud, any line ending. Commands (upper or lower case):
//   A B C D E F   select a servo (A = base_yaw ... F = gripper). Stops any movement.
//   +             selected servo starts moving +1° every 2 s (keeps going until S)
//   -             selected servo starts moving -1° every 2 s (keeps going until S)
//   S             STOP: no more movement, every servo holds where it is
//   ?             print the angle of every servo
// Each step prints the angle: write down the one where the link is where you want it
// (center = arm straight up, min / max = just before it touches anything).

#include <ESP32Servo.h>

const uint8_t N = 6;
const char *NAMES[N] = {"base_yaw", "shoulder", "elbow", "wrist_pitch", "wrist_roll", "gripper"};
const uint8_t PINS[N] = {17, 18, 19, 21, 22, 23};
const float START_DEG[N] = {90, 90, 90, 70, 90, 90};   // = REST_DEG of the bridge sketch
const float MIN_DEG = 5, MAX_DEG = 175;                 // MG996R: 5° away from its stops
const int PULSE_MIN_US = 500, PULSE_MAX_US = 2500;      // 0° = 500 us, 180° = 2500 us
const uint32_t STEP_MS = 2000;                          // one step every 2 seconds
const float STEP_DEG = 1;

Servo servos[N];
float angle[N];
int8_t selected = -1;   // -1 = none
int8_t dir = 0;         // +1, -1 or 0 (stopped)
uint32_t lastStep = 0;

int toMicros(float deg) {
  return PULSE_MIN_US + (int)lroundf((PULSE_MAX_US - PULSE_MIN_US) * deg / 180.0f);
}

void writeServo(uint8_t i) { servos[i].writeMicroseconds(toMicros(angle[i])); }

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
  ESP32PWM::allocateTimer(0);
  ESP32PWM::allocateTimer(1);
  ESP32PWM::allocateTimer(2);
  ESP32PWM::allocateTimer(3);
  for (uint8_t i = 0; i < N; i++) {
    angle[i] = START_DEG[i];
    servos[i].setPeriodHertz(50);
    servos[i].attach(PINS[i], PULSE_MIN_US, PULSE_MAX_US);
    writeServo(i);
    delay(150);  // one at a time: avoids a supply brown-out
  }
  Serial.println("Calibration ready. A-F select, + / - move 1 deg every 2 s, S stop, ? angles");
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
