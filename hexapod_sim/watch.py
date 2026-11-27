"""
Live-Ansicht: zeigt den neuesten Trainingsstand in Echtzeit und lädt automatisch nach,
sobald train.py einen neuen Checkpoint speichert.

  python watch.py                        # Live-Fenster
  python watch.py --ckpt runs/snap_0050M.zip
  python watch.py --record story.mp4     # Insta-Story-Video (1080x1920) ohne Fenster

Steuerung im Fenster:
  Pfeil hoch/runter  vor/zurück      Pfeil links/rechts  seitwärts
  Bild hoch/runter   drehen           Ende                stehen bleiben
  Pos1               Auto-Demo an/aus (Standard: an)
"""
import argparse
import math
import os
import shutil
import subprocess
import time

import mujoco
import numpy as np

import config as C
from hexapod_env import HexapodEnv
from policy_np import forward, load_policy

HERE = os.path.dirname(os.path.abspath(__file__))
DEMO = [((0.20, 0, 0), "vorwärts"), ((0.0, 0, 0.5), "links drehen"), ((0.0, 0.10, 0), "seitwärts links"),
        ((-0.12, 0, 0), "rückwärts"), ((0.15, 0, -0.4), "Rechtskurve"), ((0, 0, 0), "stehen")]
DEMO_SECONDS = 5.0


class Pilot:
    def __init__(self):
        self.auto, self.cmd, self.t0 = True, [0.0, 0.0, 0.0], time.time()
        self.label = ""

    def key(self, k):
        step = {265: (0, 0.05), 264: (0, -0.05), 263: (1, 0.04), 262: (1, -0.04), 266: (2, 0.2), 267: (2, -0.2)}
        if k in step:
            self.auto = False
            i, d = step[k]
            lo, hi = (C.CMD_VX, C.CMD_VY, C.CMD_WZ)[i]
            self.cmd[i] = float(np.clip(self.cmd[i] + d, lo, hi))
            print(f"Kommando vx={self.cmd[0]:+.2f} vy={self.cmd[1]:+.2f} wz={self.cmd[2]:+.2f}")
        elif k == 269:
            self.auto, self.cmd = False, [0.0, 0.0, 0.0]
        elif k == 268:
            self.auto = not self.auto
            self.t0 = time.time()
            print("Auto-Demo", "an" if self.auto else "aus")

    def command(self, t):
        if self.auto:
            c, self.label = DEMO[int(t / DEMO_SECONDS) % len(DEMO)]
            return c
        return self.cmd


def find_ckpt(path):
    if path:
        return path, path.replace(".zip", "_vecnorm.pkl")
    return os.path.join(HERE, "runs", "latest.zip"), os.path.join(HERE, "runs", "latest_vecnorm.pkl")


def wait_and_load(zp, vp, last_mtime=None):
    while True:
        try:
            mt = os.path.getmtime(zp)
            if mt == last_mtime:
                return None, mt
            pol, _ = load_policy(zp, vp)
            return pol, mt
        except (FileNotFoundError, EOFError, OSError, ValueError):
            if last_mtime is not None:
                return None, last_mtime
            print("Warte auf ersten Checkpoint von train.py ...", flush=True)
            time.sleep(5)


def live(args):
    import mujoco.viewer
    zp, vp = find_ckpt(args.ckpt)
    pol, mt = wait_and_load(zp, vp)
    print(f"Policy geladen ({pol['steps']/1e6:.2f} M Trainingsschritte)")
    env = HexapodEnv(randomize=False)
    pilot = Pilot()
    env.set_command(0, 0, 0)
    obs, _ = env.reset()
    last_check = time.time()
    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=pilot.key) as v:
        v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        v.cam.trackbodyid = env.torso_id
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 1.0, -25, 135
        t_sim, wall0, label = 0.0, time.time(), None
        while v.is_running():
            t0 = time.time()
            env.set_command(*pilot.command(time.time() - pilot.t0))
            if pilot.auto and pilot.label != label:
                label = pilot.label
                print("Demo:", label)
            act = forward(pol, obs)
            obs, r, term, trunc, info = env.step(act)
            v.sync()
            if term or trunc:
                obs, _ = env.reset()
            if time.time() - last_check > 5 and not args.ckpt:
                last_check = time.time()
                new, mt = wait_and_load(zp, vp, mt)
                if new:
                    pol = new
                    print(f"Neuer Stand geladen: {pol['steps']/1e6:.2f} M Schritte")
                    obs, _ = env.reset()
            dt = C.CONTROL_DT - (time.time() - t0)
            if dt > 0:
                time.sleep(dt)


def record(args):
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg fehlt (sudo apt install ffmpeg)")
    zp, vp = find_ckpt(args.ckpt)
    pol, _ = wait_and_load(zp, vp)
    env = HexapodEnv(randomize=False)
    env.set_command(0, 0, 0)
    obs, _ = env.reset(seed=3)
    W, H, fps = 1080, 1920, 50
    ren = mujoco.Renderer(env.model, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = env.torso_id
    cam.distance, cam.elevation = 0.85, -22
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                           "-crf", "20", "-pix_fmt", "yuv420p", args.record], stdin=subprocess.PIPE)
    n = int(args.seconds * fps)
    for i in range(n):
        t = i / fps
        env.set_command(*DEMO[int(t / DEMO_SECONDS) % len(DEMO)][0])
        obs, _, term, trunc, _ = env.step(forward(pol, obs))
        if term or trunc:
            obs, _ = env.reset()
        cam.azimuth = 135 + 360 * t / args.seconds          # einmal rundherum
        ren.update_scene(env.data, camera=cam)
        ff.stdin.write(ren.render().tobytes())
    ff.stdin.close()
    ff.wait()
    print(f"Video gespeichert: {args.record} ({args.seconds:.0f} s, 1080x1920)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", help="bestimmter Checkpoint statt runs/latest.zip")
    ap.add_argument("--record", help="MP4 rendern statt Live-Fenster")
    ap.add_argument("--seconds", type=float, default=15)
    a = ap.parse_args()
    record(a) if a.record else live(a)
