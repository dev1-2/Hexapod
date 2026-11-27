# Hexapod

Sechsbeiniger Laufroboter mit sechseckigem Mainboard, der eine volle Getränkedose tragen kann,
und einer Simulation, in der er per Reinforcement Learning selbst laufen lernt.

*made by Jasper*

![PCB Oberseite](hexapod_2d_view.png)

## Inhalt

| Pfad | Was |
|---|---|
| `hexapod.kicad_pro` + `*.kicad_sch` | Schaltplan (KiCad 9), hierarchisch: Power-Eingang, Servo-Domänen, Logik, Stecker |
| `hexapod.kicad_pcb` | Mainboard Rev A: Sechseck 200 mm Ecke-zu-Ecke, 2 Lagen, 1,6 mm, 2 oz Kupfer |
| `hexapod.kicad_dru` | eigene Design-Regeln (Hochstrom-Netze, 2-oz-Abstände) |
| `hexapod_3d.glb` | 3D-Modell der bestückten Platine (z. B. im Browser ansehen) |
| `hexapod_drc_report.txt` | letzter DRC-Bericht |
| `hexapod_sim/` | MuJoCo-Simulation, RL-Training (PPO) und Export des Netzes auf den ESP32-S3, siehe [hexapod_sim/README.md](hexapod_sim/README.md) |

## Hardware in Kürze

- **Akku:** 3S LiPo über XT60, Hauptschalter, 30-A-Sicherung, Not-Aus
- **Servos:** 18 × DS3218 auf drei getrennten 6-V-Domänen (je ein UBEC für ein Beinpaar: A = L1+R1, B = L2+R2, C = L3+R3), Strommessung mit INA226
- **Logik:** ESP32-S3 DevKit, 2 × PCA9685 (PWM), Pegelwandler 74HCT245, IMU-Header, Buzzer, UART
- **Mechanik:** 12 M3-Löcher für die Servo-Buchten (paarweise an den Ecken), 4 Löcher für den Dosenhalter

## Simulation & KI

Ein kleines neuronales Netz (29 → 64 → 64 → 18, etwa 7k Parameter) lernt in MuJoCo das Laufen.
Es sieht nur, was der echte Pod messen kann (IMU, Kommando, Takt), und läuft daher direkt auf dem ESP32-S3.
Das mitgelieferte Modell `hexapod_sim/runs/final_v1.zip` hat ~141 Mio. Schritte trainiert
(≈ 780 h Lauferfahrung in einer Nacht).

```bash
cd hexapod_sim
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python watch.py --ckpt runs/final_v1.zip     # anschauen
python train.py --watch                      # selbst trainieren
```

## Status / offene Punkte (Rev A)

- [ ] Signal-Leiterbahnen noch nicht fertig geroutet (Power-Flächen und GND fertig, DRC sonst ohne Fehler)
- [ ] N-FET für den Verpolschutz (Q1) final auswählen
- [ ] Polarität XT60 Pad 1 und Belastbarkeit der Keystone-3568-Kontakte (20 vs. 30 A) prüfen
- [ ] Antennen-Position des DevKits gegen das Datenblatt prüfen
- [ ] LCSC-Teilenummern verifizieren
- [ ] Beinlängen und Massen in `hexapod_sim/config.py` an die echte Mechanik anpassen und neu trainieren
- [ ] Servo-Zuordnung, Drehrichtungen und IMU-Achsen im ESP32-Sketch eintragen
