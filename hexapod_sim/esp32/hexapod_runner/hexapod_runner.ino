// Hexapod-Runner für ESP32-S3: führt die in der Simulation trainierte Policy aus.
//
// Vorher: in hexapod_sim/  ->  python export_esp32.py
//         (erzeugt hexapod_policy.c/.h und hexapod_config.h in diesem Ordner)
// Bibliothek: "Adafruit PWM Servo Driver Library" (Arduino-Bibliotheksverwalter)
//
// ANPASSEN vor dem ersten Start (markiert mit >>>):
//   - Servo-Zuordnung PCA9685-Board/Kanal, Drehrichtung, Trim
//   - IMU-Achsen (wie die IMU auf J33 relativ zum Körper sitzt)
// Erster Test: Beine ab (oder Pod aufgebockt) und mit "s" nur Stand-Pose fahren.
//
// Befehle über USB-Seriell (115200):  w vx vy wz   z.B. "w 0.2 0 0" | s = stehen | x = Servos aus

#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>
#include <math.h>
#include "hexapod_policy.h"
#include "hexapod_config.h"

// >>> I2C-Pins und Adressen
#define I2C_SDA 8
#define I2C_SCL 9
Adafruit_PWMServoDriver pca[2] = {Adafruit_PWMServoDriver(0x40), Adafruit_PWMServoDriver(0x41)};
#define MPU_ADDR 0x68                 // MPU-6050 / 6500 an J33

// >>> Zuordnung Gelenk -> {Board, Kanal}. Reihenfolge: L1,R1,L2,R2,L3,R3 je coxa,femur,tibia
static const uint8_t SERVO_MAP[18][2] = {
  {0, 0}, {0, 1}, {0, 2},   {1, 0}, {1, 1}, {1, 2},    // L1, R1
  {0, 4}, {0, 5}, {0, 6},   {1, 4}, {1, 5}, {1, 6},    // L2, R2
  {0, 8}, {0, 9}, {0, 10},  {1, 8}, {1, 9}, {1, 10},   // L3, R3
};
// >>> +1/-1: so wählen, dass positiver Winkel wie in der Sim dreht
//     (coxa: gegen Uhrzeigersinn von oben, femur/tibia: Bein nach unten)
static const int8_t SERVO_DIR[18] = {1,1,1, 1,-1,-1, 1,1,1, 1,-1,-1, 1,1,1, 1,-1,-1};
// >>> Trim in µs, damit Winkel 0 wirklich "Bein gerade raus" ist
static const int16_t SERVO_TRIM[18] = {0};
// >>> IMU-Achsen -> Körper (x vorne, y links, z oben). Zeile i = Körperachse i aus IMU-Achsen.
static const float IMU_TO_BODY[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};

static float obs[HEXAPOD_OBS_DIM], act[HEXAPOD_ACT_DIM], target[18];
static float grav[3] = {0, 0, -1}, gyro[3], cmd[3];
static float phase = 0;
static enum { OFF, STAND, WALK } mode = STAND;

static void writeServo(int j, float rad) {
  float us = SERVO_CENTER_US + SERVO_DIR[j] * rad * SERVO_US_PER_RAD + SERVO_TRIM[j];
  us = constrain(us, 500.f, 2500.f);
  pca[SERVO_MAP[j][0]].writeMicroseconds(SERVO_MAP[j][1], (uint16_t)us);
}

static void servosOff() {
  for (int j = 0; j < 18; j++) pca[SERVO_MAP[j][0]].setPWM(SERVO_MAP[j][1], 0, 4096);
}

static void mpuInit() {
  Wire.beginTransmission(MPU_ADDR); Wire.write(0x6B); Wire.write(0x00); Wire.endTransmission(); // wach
  Wire.beginTransmission(MPU_ADDR); Wire.write(0x1C); Wire.write(0x08); Wire.endTransmission(); // ±4 g
  Wire.beginTransmission(MPU_ADDR); Wire.write(0x1B); Wire.write(0x08); Wire.endTransmission(); // ±500 °/s
  Wire.beginTransmission(MPU_ADDR); Wire.write(0x1A); Wire.write(0x03); Wire.endTransmission(); // DLPF 44 Hz
}

// Schwerkraft-Richtung im Körper-Frame: Gyro integrieren + Beschleunigung als Korrektur
static void imuUpdate(float dt) {
  Wire.beginTransmission(MPU_ADDR); Wire.write(0x3B); Wire.endTransmission(false);
  Wire.requestFrom(MPU_ADDR, 14);
  int16_t r[7];
  for (int i = 0; i < 7; i++) r[i] = (Wire.read() << 8) | Wire.read();
  float ai[3] = {r[0] / 8192.f, r[1] / 8192.f, r[2] / 8192.f};
  float wi[3] = {r[4] / 65.5f * DEG_TO_RAD, r[5] / 65.5f * DEG_TO_RAD, r[6] / 65.5f * DEG_TO_RAD};
  float a[3], w[3];
  for (int i = 0; i < 3; i++) {
    a[i] = IMU_TO_BODY[i][0] * ai[0] + IMU_TO_BODY[i][1] * ai[1] + IMU_TO_BODY[i][2] * ai[2];
    w[i] = IMU_TO_BODY[i][0] * wi[0] + IMU_TO_BODY[i][1] * wi[1] + IMU_TO_BODY[i][2] * wi[2];
    gyro[i] = w[i];
  }
  // dg/dt = g x w
  float g[3] = {grav[0] + dt * (grav[1] * w[2] - grav[2] * w[1]),
                grav[1] + dt * (grav[2] * w[0] - grav[0] * w[2]),
                grav[2] + dt * (grav[0] * w[1] - grav[1] * w[0])};
  float an = sqrtf(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
  if (an > 0.5f && an < 1.5f)                      // nur bei plausibler Beschleunigung korrigieren
    for (int i = 0; i < 3; i++) g[i] = 0.98f * g[i] + 0.02f * (-a[i] / an);
  float gn = sqrtf(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
  for (int i = 0; i < 3; i++) grav[i] = g[i] / gn;
}

static void readSerial() {
  if (!Serial.available()) return;
  String s = Serial.readStringUntil('\n');
  s.trim();
  if (s.startsWith("w")) {
    float v[3] = {0, 0, 0};
    sscanf(s.c_str() + 1, "%f %f %f", &v[0], &v[1], &v[2]);
    for (int i = 0; i < 3; i++) cmd[i] = constrain(v[i], CMD_MIN[i], CMD_MAX[i]);
    mode = WALK;
  } else if (s == "s") { mode = STAND; cmd[0] = cmd[1] = cmd[2] = 0; }
  else if (s == "x") { mode = OFF; servosOff(); }
  Serial.printf("mode=%d cmd=%.2f %.2f %.2f\n", mode, cmd[0], cmd[1], cmd[2]);
}

void setup() {
  Serial.begin(115200);
  Wire.begin(I2C_SDA, I2C_SCL, 400000);
  for (auto &p : pca) { p.begin(); p.setOscillatorFrequency(25000000); p.setPWMFreq(50); }
  mpuInit();
  for (int j = 0; j < 18; j++) { target[j] = NOMINAL[j]; writeServo(j, target[j]); act[j] = 0; }
  delay(1000);
}

void loop() {
  static uint32_t next = micros();
  const uint32_t period = (uint32_t)(CONTROL_DT * 1e6f);
  while ((int32_t)(micros() - next) < 0) {}
  next += period;

  readSerial();
  imuUpdate(CONTROL_DT);
  if (grav[2] > -0.5f && mode == WALK) { mode = STAND; Serial.println("Kippt! -> STAND"); }
  if (mode == OFF) return;

  float goal[18];
  if (mode == WALK) {
    // Observation exakt wie in hexapod_env.py
    obs[0] = grav[0]; obs[1] = grav[1]; obs[2] = grav[2];
    obs[3] = gyro[0]; obs[4] = gyro[1]; obs[5] = gyro[2];
    obs[6] = cmd[0];  obs[7] = cmd[1];  obs[8] = cmd[2];
    obs[9] = sinf(2 * PI * phase); obs[10] = cosf(2 * PI * phase);
    for (int j = 0; j < 18; j++) obs[11 + j] = act[j];
    hexapod_policy_run(obs, act);
    for (int j = 0; j < 18; j++) goal[j] = NOMINAL[j] + act[j] * ACTION_SCALE[j];
  } else {
    for (int j = 0; j < 18; j++) { goal[j] = NOMINAL[j]; act[j] = 0; }
  }
  phase += GAIT_FREQ * CONTROL_DT;
  if (phase >= 1.f) phase -= 1.f;

  const float maxStep = SERVO_SPEED * CONTROL_DT;   // wie in der Sim
  for (int j = 0; j < 18; j++) {
    float g = constrain(goal[j], JOINT_MIN[j], JOINT_MAX[j]);
    target[j] += constrain(g - target[j], -maxStep, maxStep);
    writeServo(j, target[j]);
  }
}
