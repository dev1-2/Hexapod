"""
Policy ohne PyTorch: nur die Gewichte + Normalisierung als numpy.
Genau diese Rechnung läuft später 1:1 als C auf dem ESP32 (siehe export_esp32.py).
"""
import pickle
import numpy as np


def load_policy(zip_path, vecnorm_path):
    """Lädt das Actor-Netz aus einem SB3-PPO-Checkpoint."""
    from stable_baselines3 import PPO
    model = PPO.load(zip_path, device="cpu")
    layers = []
    for mod in model.policy.mlp_extractor.policy_net:
        if hasattr(mod, "weight"):
            layers.append((mod.weight.detach().numpy().astype(np.float32),
                           mod.bias.detach().numpy().astype(np.float32)))
    an = model.policy.action_net
    layers.append((an.weight.detach().numpy().astype(np.float32),
                   an.bias.detach().numpy().astype(np.float32)))
    with open(vecnorm_path, "rb") as f:
        vn = pickle.load(f)
    norm = dict(mean=vn.obs_rms.mean.astype(np.float32), var=vn.obs_rms.var.astype(np.float32),
                clip=float(vn.clip_obs), eps=float(vn.epsilon))
    return dict(layers=layers, norm=norm, steps=int(model.num_timesteps)), model


def forward(pol, obs):
    """obs (roh) -> Aktion in [-1, 1]. Versteckte Schichten tanh, letzte linear."""
    n = pol["norm"]
    x = np.clip((obs - n["mean"]) / np.sqrt(n["var"] + n["eps"]), -n["clip"], n["clip"]).astype(np.float32)
    L = pol["layers"]
    for i, (W, b) in enumerate(L):
        x = W @ x + b
        if i < len(L) - 1:
            x = np.tanh(x)
    return np.clip(x, -1.0, 1.0)
