"""
Training mit PPO auf allen CPU-Kernen, so schnell es geht.

  python train.py --watch          # trainieren + Live-Fenster
  python train.py --resume --watch # weitertrainieren
  Strg+C                           # speichert und beendet

Checkpoints: runs/latest.zip + runs/latest_vecnorm.pkl (Live-Viewer & Export lesen die)
             runs/snap_XXXM.zip (Sicherung alle 5 Mio. Schritte)
"""
import argparse
import os
import subprocess
import sys
import time

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

import config as C
from hexapod_env import HexapodEnv

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")


def make_env(rank, seed):
    def _init():
        return HexapodEnv(randomize=True, seed=seed + rank)
    return _init


def save_latest(model, venv):
    tmp_zip = os.path.join(RUNS, "latest_tmp.zip")
    tmp_pkl = os.path.join(RUNS, "latest_vecnorm_tmp.pkl")
    model.save(tmp_zip)
    venv.save(tmp_pkl)
    os.replace(tmp_pkl, os.path.join(RUNS, "latest_vecnorm.pkl"))
    os.replace(tmp_zip, os.path.join(RUNS, "latest.zip"))      # zip zuletzt = Signal an Viewer


class Progress(BaseCallback):
    def __init__(self, save_every, snap_every):
        super().__init__()
        self.save_every, self.snap_every = save_every, snap_every
        self.next_save, self.next_snap = save_every, snap_every
        self.t0 = time.time()
        self.n0 = 0

    def _on_training_start(self):
        self.n0 = self.num_timesteps
        self.next_save = self.n0 + self.save_every
        self.next_snap = (self.n0 // self.snap_every + 1) * self.snap_every

    def _on_step(self):
        n = self.num_timesteps
        if n >= self.next_save:
            self.next_save += self.save_every
            save_latest(self.model, self.training_env)
            buf = self.model.ep_info_buffer
            if buf:
                rew = sum(e["r"] for e in buf) / len(buf)
                ln = sum(e["l"] for e in buf) / len(buf)
            else:
                rew = ln = float("nan")
            sps = (n - self.n0) / max(1e-6, time.time() - self.t0)
            print(f"[{n/1e6:7.2f} M Schritte | {sps:6.0f}/s | {n*C.CONTROL_DT/3600:6.1f} h Sim-Zeit] "
                  f"Reward/Episode {rew:7.2f}   Episodenlänge {ln:6.0f}/1000", flush=True)
        if n >= self.next_snap:
            self.next_snap += self.snap_every
            self.model.save(os.path.join(RUNS, f"snap_{n // 1_000_000:04d}M.zip"))
            self.training_env.save(os.path.join(RUNS, f"snap_{n // 1_000_000:04d}M_vecnorm.pkl"))
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=os.cpu_count(), help="parallele Simulationen")
    ap.add_argument("--steps", type=float, default=1e9, help="max. Schritte (Standard: bis Strg+C)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--watch", action="store_true", help="Live-Fenster parallel starten")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(RUNS, exist_ok=True)
    torch.set_num_threads(max(1, min(4, os.cpu_count() // 2)))

    venv = SubprocVecEnv([make_env(i, args.seed * 1000) for i in range(args.envs)], start_method="spawn")
    venv = VecMonitor(venv)
    latest = os.path.join(RUNS, "latest.zip")
    vn_path = os.path.join(RUNS, "latest_vecnorm.pkl")

    if args.resume and os.path.exists(latest):
        venv = VecNormalize.load(vn_path, venv)
        venv.training = True
        model = PPO.load(latest, env=venv, device="cpu")
        print(f"Weiter ab {model.num_timesteps/1e6:.2f} M Schritten")
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
        n_steps = 1024
        model = PPO(
            "MlpPolicy", venv, device="cpu", seed=args.seed,
            n_steps=n_steps, batch_size=n_steps * args.envs // 4, n_epochs=5,
            learning_rate=3e-4, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
            ent_coef=0.0, vf_coef=0.5, max_grad_norm=1.0, target_kl=0.03,
            policy_kwargs=dict(net_arch=dict(pi=C.HIDDEN, vf=[256, 256]),
                               activation_fn=torch.nn.Tanh, log_std_init=-1.0),
            verbose=0,
        )

    watcher = None
    if args.watch:
        watcher = subprocess.Popen([sys.executable, os.path.join(HERE, "watch.py")])

    print(f"Training läuft mit {args.envs} parallelen Simulationen. Strg+C zum Beenden.", flush=True)
    try:
        model.learn(total_timesteps=int(args.steps), callback=Progress(200_000, 5_000_000),
                    reset_num_timesteps=not args.resume)
    except KeyboardInterrupt:
        print("\nAbbruch, speichere ...")
    finally:
        save_latest(model, venv)
        try:
            venv.close()
        except Exception:
            pass
        print(f"Gespeichert: {latest}")
        if watcher:
            watcher.terminate()


if __name__ == "__main__":
    main()
