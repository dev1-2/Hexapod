"""
Zentrale Roboter-Parameter. Wird von Simulation UND ESP32-Export benutzt,
damit Sim und echter Pod garantiert dieselben Zahlen haben.

Koordinaten (Sim): x = vorne, y = links, z = oben.
Werte mit (ANNAHME) bitte an den echten Aufbau anpassen und neu trainieren.
"""
import math

# ---------------------------------------------------------------- Geometrie
# PCB: Sechseck 200 mm Ecke-zu-Ecke, Beine sitzen an den Ecken.
BODY_R = 0.100          # Umkreisradius Körper-Sechseck [m]
BODY_THICK = 0.040      # Höhe Körper (PCB + Rahmen + Akku) [m]  (ANNAHME)
MOUNT_R = 0.080         # Abstand Mitte -> Coxa-Drehachse [m]   (ANNAHME)

COXA_L = 0.045          # [m] (ANNAHME)
FEMUR_L = 0.080         # [m] (ANNAHME)
TIBIA_L = 0.120         # [m] (ANNAHME)
FOOT_R = 0.010          # Fußkugel-Radius [m]

# Reihenfolge = Reihenfolge im Netz-Output (je Bein: coxa, femur, tibia)
LEG_NAMES = ["L1", "R1", "L2", "R2", "L3", "R3"]
# Richtung der Ecke (Sim: 0° = vorne, +90° = links). Passt zum PCB-Layout.
LEG_YAW_DEG = {"L1": 30, "R1": -30, "L2": 90, "R2": -90, "L3": 150, "R3": -150}

# ---------------------------------------------------------------- Massen [kg]
BODY_MASS = 1.06        # PCB, Akku 3S, UBECs, Rahmen, 6 Coxa-Servos (ANNAHME)
COXA_MASS = 0.080       # Femur-Servo + Halter
FEMUR_MASS = 0.085      # Tibia-Servo + Halter
TIBIA_MASS = 0.035
PAYLOAD_MAX = 0.45      # volle Dose (330 ml + Dose) mit Reserve
CAN_R, CAN_H = 0.033, 0.115

# ---------------------------------------------------------------- Servos (DS3218 @ 6 V)
SERVO_TORQUE = 1.8      # Nm (≈ 18-20 kg·cm, konservativ)
SERVO_SPEED = 6.5       # rad/s (0.16 s / 60°)
SERVO_KP = 12.0         # Nm/rad  (Positionsregler im Servo, modelliert)
SERVO_KV = 0.25         # Nm·s/rad
SERVO_ARMATURE = 0.005  # Getriebe-Trägheit
SERVO_US_PER_RAD = 2000.0 / math.pi   # 500..2500 µs = 180°
SERVO_CENTER_US = 1500.0
# Gelenkwinkel (coxa, femur, tibia), den der Servo bei 1500 µs hat: so wird das Horn aufgesteckt.
# Bei der Tibia geht 0 nicht: 1,80 rad wären 2646 µs, der Servo hört aber bei 2500 µs auf.
SERVO_ZERO = [0.0, 0.0, 1.40]         # Tibia bei 1500 µs um 80° abgewinkelt

# Gelenkwinkel [rad]. Femur/Tibia: positiv = nach unten drehen.
NOMINAL = [0.0, -0.40, 1.80]          # Stand-Pose je Bein (coxa, femur, tibia)
JOINT_MIN = [-0.80, -1.40, 0.20]
JOINT_MAX = [0.80, 1.20, 2.60]
ACTION_SCALE = [0.40, 0.50, 0.50]     # Netz-Output ±1 -> ±scale um NOMINAL

# ---------------------------------------------------------------- Regelung
CONTROL_DT = 0.02       # 50 Hz Policy-Takt (auch auf dem ESP32)
PHYS_DT = 0.004         # Physik-Schritt
GAIT_FREQ = 1.5         # Hz, Takt-Signal fürs Netz (sin/cos)

# Kommando-Bereiche beim Training
CMD_VX = (-0.15, 0.30)  # m/s
CMD_VY = (-0.12, 0.12)  # m/s
CMD_WZ = (-0.60, 0.60)  # rad/s

# ---------------------------------------------------------------- Netz
HIDDEN = [64, 64]       # klein genug für ESP32-S3 (≈ 7k Parameter, < 0.5 ms)
N_JOINTS = 18
# Observation (nur was der echte Pod messen kann, die Servos haben kein Feedback):
#   0..2   Schwerkraft-Vektor im Körper-Frame (aus IMU)
#   3..5   Gyro [rad/s] im Körper-Frame
#   6..8   Kommando vx, vy, wz
#   9..10  sin/cos Gangtakt
#   11..28 letzte Aktion (18)
OBS_DIM = 3 + 3 + 3 + 2 + N_JOINTS


def nominal_vector():
    return [v for _ in LEG_NAMES for v in NOMINAL]


def per_joint(lst):
    return [v for _ in LEG_NAMES for v in lst]


def stand_height():
    """Höhe der Körpermitte über Boden in der Stand-Pose."""
    q1, q2 = NOMINAL[1], NOMINAL[1] + NOMINAL[2]
    dz = FEMUR_L * math.sin(q1) + TIBIA_L * math.sin(q2)   # positiv = nach unten
    return dz + FOOT_R
