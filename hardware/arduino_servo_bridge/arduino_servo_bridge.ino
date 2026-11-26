// Serial → servo bridge for the 6-DOF arm.
// Hardware: Arduino (Uno/Nano/Mega) + PCA9685 (I2C) + external 5-6 V supply for the servos.
// Library: "Adafruit PWM Servo Driver Library" (Arduino IDE Library Manager).
//
// Protocol: "J d0 d1 d2 d3 d4 d5\n"  (0-180 degrees per channel), sent by arm_ai/hardware.py.
// Safety: each servo moves at most MAX_STEP_DEG per cycle to avoid sudden jumps.

#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>

const uint8_t N_SERVOS = 6;
const float MAX_STEP_DEG = 3.0;       // per 10 ms cycle → 300 deg/s max
const uint16_t PULSE_MIN_US = 500;    // adjust for your servos (DS3218: 500-2500 us)
const uint16_t PULSE_MAX_US = 2500;

Adafruit_PWMServoDriver pwm;
float target[N_SERVOS] = {90, 90, 90, 90, 90, 70};
float current[N_SERVOS] = {90, 90, 90, 90, 90, 70};
char buf[96];
uint8_t len = 0;

void writeServo(uint8_t ch, float deg) {
  deg = constrain(deg, 0, 180);
  uint16_t us = PULSE_MIN_US + (uint16_t)((PULSE_MAX_US - PULSE_MIN_US) * deg / 180.0);
  pwm.writeMicroseconds(ch, us);
}

void parseLine(char *line) {
  if (line[0] != 'J') return;
  char *tok = strtok(line + 1, " ");
  for (uint8_t i = 0; i < N_SERVOS && tok; i++, tok = strtok(NULL, " ")) {
    target[i] = constrain(atof(tok), 0, 180);
  }
}

void setup() {
  Serial.begin(115200);
  pwm.begin();
  pwm.setOscillatorFrequency(27000000);
  pwm.setPWMFreq(50);
  delay(10);
  for (uint8_t i = 0; i < N_SERVOS; i++) writeServo(i, current[i]);
  Serial.println("arm bridge ready");
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') {
      buf[len] = '\0';
      parseLine(buf);
      len = 0;
    } else if (len < sizeof(buf) - 1) {
      buf[len++] = c;
    }
  }
  static unsigned long last = 0;
  if (millis() - last >= 10) {
    last = millis();
    for (uint8_t i = 0; i < N_SERVOS; i++) {
      float d = constrain(target[i] - current[i], -MAX_STEP_DEG, MAX_STEP_DEG);
      current[i] += d;
      writeServo(i, current[i]);
    }
  }
}
