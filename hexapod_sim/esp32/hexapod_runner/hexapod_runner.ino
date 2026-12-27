// Hexapod-Runner für ESP32-S3: führt die in der Simulation trainierte Policy aus.
//
// Vorher: in hexapod_sim/  ->  python export_esp32.py
//         (erzeugt hexapod_policy.c/.h und hexapod_config.h in diesem Ordner)
// Bibliothek: "Adafruit PWM Servo Driver Library" (Arduino-Bibliotheksverwalter)
//
// ANPASSEN vor dem ersten Start (markiert mit >>>):
//   - Drehrichtung und Trim je Servo
//   - IMU-Achsen (wie die IMU auf J33 relativ zum Körper sitzt)
// Pins, Adressen und Kanäle gehören zur Platine Rev A (hexapod.kicad_pcb).
// Erster Test: Beine ab (oder Pod aufgebockt) und mit "s" nur Stand-Pose fahren.
//
// Befehle über USB-Seriell (115200):  w vx vy wz   z.B. "w 0.2 0 0" | s = stehen | x = Servos aus

#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>
#include <math.h>
#include "hexapod_policy.h"
#include "hexapod_config.h"

// Pins und Adressen der Platine Rev A
#define I2C_SDA 8
#define I2C_SCL 9
#define SERVO_OE 10                   // /OE beider PCA9685. R16 zieht auf 3,3 V: ohne LOW bekommt kein Servo ein Signal
#define SERVO_EN 11                   // schaltet über den Not-Aus-Kontakt (J31) die Servo-Versorgung ein
Adafruit_PWMServoDriver pca[2] = {Adafruit_PWMServoDriver(0x41), Adafruit_PWMServoDriver(0x42)};  // U7 links, U8 rechts
#define MPU_ADDR 0x68                 // IMU-Modul an J33: MPU-6050 / 6500 ...
#define LSM_ADDR 0x6A                 // ... oder LSM6DSL (SA0 an GND, sonst 0x6B)

// Zuordnung Gelenk -> {Board, Kanal}. Reihenfolge: L1,R1,L2,R2,L3,R3 je coxa,femur,tibia
static const uint8_t SERVO_MAP[18][2] = {
  {0, 0}, {0, 1}, {0, 2},   {1, 0}, {1, 1}, {1, 2},    // L1 (J10-J12), R1 (J19-J21)
  {0, 3}, {0, 4}, {0, 5},   {1, 3}, {1, 4}, {1, 5},    // L2 (J13-J15), R2 (J22-J24)
  {0, 6}, {0, 7}, {0, 8},   {1, 6}, {1, 7}, {1, 8},    // L3 (J16-J18), R3 (J25-J27)
};
// >>> +1/-1: so wählen, dass positiver Winkel wie in der Sim dreht
//     (coxa: gegen Uhrzeigersinn von oben, femur/tibia: Bein nach unten)
static const int8_t SERVO_DIR[18] = {1,1,1, 1,-1,-1, 1,1,1, 1,-1,-1, 1,1,1, 1,-1,-1};
// >>> Trim in µs, damit bei 1500 µs wirklich der Winkel SERVO_ZERO ansteht
//     (coxa und femur 0 = gerade raus, tibia 1,40 rad = 80° nach unten abgewinkelt)
static const int16_t SERVO_TRIM[18] = {0};
// >>> IMU-Achsen -> Körper (x vorne, y links, z oben). Zeile i = Körperachse i aus IMU-Achsen.
static const float IMU_TO_BODY[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};

static float obs[HEXAPOD_OBS_DIM], act[HEXAPOD_ACT_DIM], target[18];
static float grav[3] = {0, 0, -1}, gyro[3], cmd[3];
static float phase = 0;
static enum { OFF, STAND, WALK } mode = STAND;
static bool imuOk = false, imuLsm = false;
static uint32_t next;                 // Zeitpunkt des nächsten Takts

static void writeServo(int j, float rad) {
  float us = SERVO_CENTER_US + SERVO_DIR[j] * (rad - SERVO_ZERO[j]) * SERVO_US_PER_RAD + SERVO_TRIM[j];
  us = constrain(us, 500.f, 2500.f);
  pca[SERVO_MAP[j][0]].writeMicroseconds(SERVO_MAP[j][1], (uint16_t)us);
}

static void servosOff() {
  for (int j = 0; j < 18; j++) pca[SERVO_MAP[j][0]].setPWM(SERVO_MAP[j][1], 0, 4096);
}

// Einen nach dem anderen: 18 Servos auf einmal ziehen beim Anlaufen den meisten Strom
static void servosOn() {
  for (int j = 0; j < 18; j++) { target[j] = NOMINAL[j]; act[j] = 0; writeServo(j, target[j]); delay(100); }
  next = micros();
}

static void imuWrite(uint8_t addr, uint8_t reg, uint8_t value) {
  Wire.beginTransmission(addr); Wire.write(reg); Wire.write(value); Wire.endTransmission();
}

static bool imuRead(uint8_t addr, uint8_t reg, uint8_t *b, int n) {
  Wire.beginTransmission(addr); Wire.write(reg);
  if (Wire.endTransmission(false) || (int)Wire.requestFrom(addr, (uint8_t)n) != n) return false;
  for (int i = 0; i < n; i++) b[i] = Wire.read();
  return true;
}

static void imuInit() {
  uint8_t id;
  if (imuRead(LSM_ADDR, 0x0F, &id, 1) && id == 0x6A) {
    imuOk = imuLsm = true;
    imuWrite(LSM_ADDR, 0x12, 0x44);                 // zusammengehörige Bytes, Adresse zählt weiter
    imuWrite(LSM_ADDR, 0x10, 0x48);                 // Beschleunigung: 104 Hz, ±4 g
    imuWrite(LSM_ADDR, 0x11, 0x44);                 // Drehrate: 104 Hz, ±500 °/s
  } else if (imuRead(MPU_ADDR, 0x75, &id, 1)) {
    imuOk = true;
    imuWrite(MPU_ADDR, 0x6B, 0x00);                 // wach
    imuWrite(MPU_ADDR, 0x1C, 0x08);                 // ±4 g
    imuWrite(MPU_ADDR, 0x1B, 0x08);                 // ±500 °/s
    imuWrite(MPU_ADDR, 0x1A, 0x03);                 // DLPF 44 Hz
  }
  Serial.println(!imuOk ? "Keine IMU an J33: nur stehen" : imuLsm ? "IMU: LSM6DSL" : "IMU: MPU-6050/6500");
}

// ai in g, wi in rad/s, noch in den Achsen des Moduls
static bool imuRaw(float ai[3], float wi[3]) {
  uint8_t b[14];
  if (imuLsm) {
    if (!imuRead(LSM_ADDR, 0x22, b, 12)) return false;          // Drehrate, dann Beschleunigung, kleines Byte zuerst
    for (int i = 0; i < 3; i++) {
      wi[i] = (int16_t)(b[2 * i + 1] << 8 | b[2 * i]) * 0.0175f * DEG_TO_RAD;
      ai[i] = (int16_t)(b[2 * i + 7] << 8 | b[2 * i + 6]) * 0.000122f;
    }
  } else {
    if (!imuRead(MPU_ADDR, 0x3B, b, 14)) return false;          // Beschleunigung, Temperatur, Drehrate, großes Byte zuerst
    for (int i = 0; i < 3; i++) {
      ai[i] = (int16_t)(b[2 * i] << 8 | b[2 * i + 1]) / 8192.f;
      wi[i] = (int16_t)(b[2 * i + 8] << 8 | b[2 * i + 9]) / 65.5f * DEG_TO_RAD;
    }
  }
  return true;
}

// Schwerkraft-Richtung im Körper-Frame: Gyro integrieren + Beschleunigung als Korrektur
static void imuUpdate(float dt) {
  float ai[3], wi[3], a[3], w[3];
  if (!imuOk || !imuRaw(ai, wi)) return;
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
  if (mode == OFF && (s.startsWith("w") || s == "s")) servosOn();
  if (s.startsWith("w")) {
    float v[3] = {0, 0, 0};
    sscanf(s.c_str() + 1, "%f %f %f", &v[0], &v[1], &v[2]);
    for (int i = 0; i < 3; i++) cmd[i] = constrain(v[i], CMD_MIN[i], CMD_MAX[i]);
    mode = imuOk ? WALK : STAND;
  } else if (s == "s") { mode = STAND; cmd[0] = cmd[1] = cmd[2] = 0; }
  else if (s == "x") { mode = OFF; servosOff(); }
  Serial.printf("mode=%d cmd=%.2f %.2f %.2f\n", mode, cmd[0], cmd[1], cmd[2]);
}

void setup() {
  pinMode(SERVO_OE, OUTPUT); digitalWrite(SERVO_OE, HIGH);
  pinMode(SERVO_EN, OUTPUT); digitalWrite(SERVO_EN, LOW);
  Serial.begin(115200);
  Wire.begin(I2C_SDA, I2C_SCL, 400000);
  for (auto &p : pca) { p.begin(); p.setOscillatorFrequency(25000000); p.setPWMFreq(50); }
  imuInit();
  servosOff();
  digitalWrite(SERVO_EN, HIGH);
  delay(300);                                       // bis die UBECs ihre 6 V haben
  digitalWrite(SERVO_OE, LOW);
  servosOn();
  delay(1000);
  next = micros();
}

void loop() {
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
