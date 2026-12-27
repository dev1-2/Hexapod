# Hexapod-Simulation mit Reinforcement Learning

Der fertige Pod (Sechseck-Körper wie das PCB, 18 × DS3218, 3S-Akku, optional eine volle Dose obendrauf)
lernt in MuJoCo selbst zu laufen. Das Netz ist klein genug für den ESP32-S3 und sieht nur Sensoren,
die der echte Pod auch hat.

## Installation (einmalig)

```bash
cd hexapod_sim
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python hexapod_env.py        # Selbsttest: Modell, Stehtest, Tempo
```

## Training

```bash
python train.py --watch            # trainiert auf allen Kernen + Live-Fenster
python train.py --resume --watch   # später weitermachen
```

- Das Training läuft im Hintergrund so schnell es geht (eine Simulation pro CPU-Kern).
- Das Fenster (`watch.py`) zeigt in Echtzeit den neuesten Stand und lädt alle 200k Schritte nach.
- Strg+C speichert sauber. Sicherungen landen alle 5 Mio. Schritte in `runs/snap_XXXXM.zip`.
- Grobe Erwartung: nach 5–10 Mio. Schritten steht/tapst er, ab 30–50 Mio. läuft er ordentlich
  (auf 8 Kernen ein paar Stunden, also gut über Nacht).

Steuerung im Fenster: Pfeiltasten = vor/zurück/seitwärts, Bild↑/↓ = drehen, Ende = stehen,
Pos1 = Auto-Demo an/aus.

## Video für Insta

```bash
python watch.py --record story.mp4 --seconds 15    # 1080×1920, Kamera fährt einmal rum
```

## Auf den ESP32

```bash
python export_esp32.py      # schreibt esp32/hexapod_runner/hexapod_policy.c/.h + hexapod_config.h
```

Dann `esp32/hexapod_runner/hexapod_runner.ino` in der Arduino IDE öffnen (Board: ESP32S3 Dev Module,
Bibliothek „Adafruit PWM Servo Driver Library“). Pins, I2C-Adressen und Kanäle passen zur Platine Rev A.
Vorher die mit `>>>` markierten Stellen anpassen: Drehrichtungen, Trim, IMU-Achsen.
Beim Aufstecken der Hörner stehen alle Servos auf 1500 µs: Coxa und Femur gerade raus, Tibia um 80° nach
unten abgewinkelt (`SERVO_ZERO` in `config.py`). Ersten Test immer aufgebockt mit `s` (nur stehen).
Befehle über den seriellen Monitor: `w 0.2 0 0` (vorwärts), `w 0 0 0.5` (drehen), `s`, `x` (Servos aus).

## Was steckt drin

| Datei | Inhalt |
|---|---|
| `config.py` | alle Maße, Massen, Servo-Daten, Stand-Pose. **(ANNAHME)**-Werte an den echten Aufbau anpassen, dann neu trainieren |
| `model.py` | erzeugt das MuJoCo-Modell aus `config.py` |
| `hexapod_env.py` | RL-Umgebung: Observation, Reward, Domain Randomization |
| `train.py` | PPO (Stable-Baselines3), parallele Simulationen, Checkpoints |
| `watch.py` | Live-Fenster und Video-Export |
| `policy_np.py` | Netz-Rechnung ohne PyTorch (identisch zum C-Code) |
| `export_esp32.py` | Netz → C, mit Gegenprobe gegen PyTorch |

**Observation (29 Werte):** Schwerkraftrichtung und Drehrate aus der IMU, Kommando (vx, vy, Drehung),
Gangtakt (sin/cos), letzte eigene Aktion. Keine Gelenkwinkel, weil die Servos keine Rückmeldung haben.

**Aktion (18 Werte):** Abweichung von der Stand-Pose je Gelenk. Wie beim echten Servo begrenzt auf
6,5 rad/s und 1,8 Nm.

**Robustheit:** In jeder Episode werden Bodenreibung, Körpermasse, Dose (0–450 g, leicht versetzt),
Servo-Kraft (±20 %), 0–20 ms Verzögerung, Sensor-Rauschen und gelegentliche Schubser zufällig gewählt.

**Belohnung:** Fahrgeschwindigkeit und Drehung wie kommandiert; Abzüge für Wackeln, Kippen,
Durchsacken, ruckartige Bewegungen und hohen Servostrom; Bonus für saubere Schritte (Fuß hebt ab).
Umfallen beendet die Episode.
