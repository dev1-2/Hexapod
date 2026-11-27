"""
Gymnasium-Umgebung: Hexapod lernt per Reinforcement Learning zu laufen.

Wichtig für später auf dem ESP32: das Netz sieht NUR, was der echte Pod messen kann
(IMU + Kommando + Takt + eigene letzte Aktion). Die DS3218 haben kein Positions-Feedback.
Domain Randomization (Reibung, Masse, Dose ja/nein, Servo-Kraft, Latenz, Stöße, Sensor-Rauschen)
macht die Policy robust genug für den Sprung Sim -> echt.
"""
import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco

import config as C
from model import build_mjcf


class HexapodEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": int(1 / C.CONTROL_DT)}

    def __init__(self, randomize=True, max_steps=1000, seed=None, render_mode=None):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_string(build_mjcf())
        self.data = mujoco.MjData(self.model)
        self.randomize = randomize
        self.max_steps = max_steps
        self.render_mode = render_mode
        self._renderer = None
        self.n_sub = int(round(C.CONTROL_DT / C.PHYS_DT))
        self.rng = np.random.default_rng(seed)

        m = self.model
        self.nominal = np.array(C.nominal_vector(), dtype=np.float64)
        self.scale = np.array(C.per_joint(C.ACTION_SCALE))
        self.qmin = np.array(C.per_joint(C.JOINT_MIN))
        self.qmax = np.array(C.per_joint(C.JOINT_MAX))
        self.floor_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.foot_ids = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{n}_foot")
                                  for n in C.LEG_NAMES])
        self.torso_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self.payload_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "payload")
        self.can_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "can")
        # Gelenk-Adressen in qpos/qvel (Reihenfolge = Aktuator-Reihenfolge)
        self.qadr = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu)])
        self.vadr = np.array([m.jnt_dofadr[m.actuator_trnid[i, 0]] for i in range(m.nu)])

        # Originalwerte für Domain Randomization merken
        self._d = dict(
            friction=m.geom_friction.copy(), mass=m.body_mass.copy(), inertia=m.body_inertia.copy(),
            ppos=m.body_pos[self.payload_id].copy(), gain=m.actuator_gainprm.copy(),
            bias=m.actuator_biasprm.copy(), force=m.actuator_forcerange.copy(),
            can_rgba=m.geom_rgba[self.can_geom].copy())
        self.h_stand = C.stand_height()

        hi = np.full(C.OBS_DIM, np.inf, dtype=np.float32)
        self.observation_space = spaces.Box(-hi, hi, dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(C.N_JOINTS,), dtype=np.float32)

        self.fixed_command = None   # vom Viewer gesetzt -> kein Zufalls-Kommando
        self.cmd = np.zeros(3)

    # ------------------------------------------------------------------ helpers
    def _sample_command(self):
        r = self.rng
        if r.random() < 0.15:
            return np.zeros(3)
        return np.array([r.uniform(*C.CMD_VX), r.uniform(*C.CMD_VY), r.uniform(*C.CMD_WZ)])

    def _randomize(self):
        m, d, r = self.model, self._d, self.rng
        m.geom_friction[:] = d["friction"]
        m.body_mass[:] = d["mass"]
        m.body_inertia[:] = d["inertia"]
        m.body_pos[self.payload_id] = d["ppos"]
        m.actuator_gainprm[:] = d["gain"]
        m.actuator_biasprm[:] = d["bias"]
        m.actuator_forcerange[:] = d["force"]
        m.geom_rgba[self.can_geom] = d["can_rgba"]
        self.latency = 0
        if not self.randomize:
            return
        mu = r.uniform(0.5, 1.25)
        m.geom_friction[self.floor_id, 0] = mu
        m.geom_friction[self.foot_ids, 0] = mu
        m.body_mass[self.torso_id] *= r.uniform(0.9, 1.15)
        # Dose: 75 % der Episoden mit Last (0..450 g), Position etwas verschoben
        if r.random() < 0.75:
            pm = r.uniform(0.05, C.PAYLOAD_MAX)
        else:
            pm = 0.001
            m.geom_rgba[self.can_geom, 3] = 0.15
        m.body_mass[self.payload_id] = pm
        m.body_inertia[self.payload_id] = d["inertia"][self.payload_id] * pm / d["mass"][self.payload_id]
        m.body_pos[self.payload_id, :2] += r.uniform(-0.03, 0.03, 2)
        # Servo-Streuung
        ks = r.uniform(0.8, 1.15, m.nu)
        m.actuator_gainprm[:, 0] = d["gain"][:, 0] * ks
        m.actuator_biasprm[:, 1] = d["bias"][:, 1] * ks
        m.actuator_forcerange[:] = d["force"] * r.uniform(0.8, 1.1, (m.nu, 1))
        self.latency = int(r.integers(0, 2))      # 0 oder 1 Takt Verzögerung

    def _foot_contacts(self):
        c = self.data.contact
        n = self.data.ncon
        if n == 0:
            return np.zeros(6, dtype=bool)
        g1, g2 = np.asarray(c.geom1[:n]), np.asarray(c.geom2[:n])
        other = np.where(g1 == self.floor_id, g2, np.where(g2 == self.floor_id, g1, -1))
        return np.isin(self.foot_ids, other)

    def _body_state(self):
        d = self.data
        R = d.xmat[self.torso_id].reshape(3, 3)          # body -> world
        grav = R.T @ np.array([0.0, 0.0, -1.0])
        v_body = R.T @ d.qvel[0:3]
        w_body = d.qvel[3:6].copy()                      # freejoint: schon im Body-Frame
        return grav, v_body, w_body

    def _obs(self):
        grav, _, w = self._body_state()
        if self.randomize:
            grav = grav + self.rng.normal(0, 0.02, 3)
            w = w + self.rng.normal(0, 0.05, 3)
        ph = 2 * math.pi * self.phase
        return np.concatenate([grav, w, self.cmd, [math.sin(ph), math.cos(ph)],
                               self.prev_action]).astype(np.float32)

    # ------------------------------------------------------------------ API
    def set_command(self, vx, vy, wz):
        self.fixed_command = np.array([vx, vy, wz], dtype=np.float64)
        self.cmd = self.fixed_command.copy()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        m, d = self.model, self.data
        self._randomize()
        mujoco.mj_resetData(m, d)
        yaw = self.rng.uniform(-math.pi, math.pi)
        d.qpos[0:3] = [0, 0, self.h_stand + 0.01]
        d.qpos[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        d.qpos[self.qadr] = self.nominal + (self.rng.normal(0, 0.05, m.nu) if self.randomize else 0)
        self.target = d.qpos[self.qadr].copy()
        d.ctrl[:] = self.target
        mujoco.mj_forward(m, d)
        self.prev_action = np.zeros(C.N_JOINTS)
        self.delayed_action = np.zeros(C.N_JOINTS)
        self.phase = self.rng.random()
        self.air_time = np.zeros(6)
        self.last_contact = np.ones(6, dtype=bool)
        self.steps = 0
        self.cmd = self.fixed_command.copy() if self.fixed_command is not None else self._sample_command()
        return self._obs(), {}

    def step(self, action):
        m, d, r = self.model, self.data, self.rng
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        applied = self.delayed_action if self.latency else a
        self.delayed_action = a

        # Servo: Zielwinkel, begrenzt durch Gelenkbereich und Servo-Geschwindigkeit
        goal = np.clip(self.nominal + applied * self.scale, self.qmin, self.qmax)
        max_step = C.SERVO_SPEED * C.CONTROL_DT
        self.target = self.target + np.clip(goal - self.target, -max_step, max_step)
        d.ctrl[:] = self.target

        if self.randomize and r.random() < 0.004:        # gelegentlicher Schubser
            d.qvel[0:2] += r.uniform(-0.3, 0.3, 2)
        for _ in range(self.n_sub):
            mujoco.mj_step(m, d)

        self.steps += 1
        self.phase = (self.phase + C.GAIT_FREQ * C.CONTROL_DT) % 1.0
        if self.fixed_command is None and r.random() < 1 / 250:
            self.cmd = self._sample_command()

        # ------------------------------------------------ Reward
        grav, v, w = self._body_state()
        z = d.qpos[2]
        cmd = self.cmd
        moving = np.linalg.norm(cmd) > 0.05

        contact = self._foot_contacts()
        first = contact & ~self.last_contact
        self.air_time += C.CONTROL_DT
        air_rew = np.sum((self.air_time - 0.15) * first) if moving else 0.0
        self.air_time[contact] = 0.0
        self.last_contact = contact

        q = d.qpos[self.qadr]
        rew = {
            "lin": 1.0 * math.exp(-np.sum((cmd[:2] - v[:2]) ** 2) / 0.02),
            "yaw": 0.5 * math.exp(-(cmd[2] - w[2]) ** 2 / 0.1),
            "vz": -2.0 * v[2] ** 2,
            "angvel": -0.05 * (w[0] ** 2 + w[1] ** 2),
            "orient": -2.0 * (grav[0] ** 2 + grav[1] ** 2),
            "height": -200.0 * max(0.0, 0.7 * self.h_stand - z) ** 2,
            "action_rate": -0.02 * np.sum((a - self.prev_action) ** 2),
            "torque": -1e-3 * np.sum(d.actuator_force ** 2),
            "air": 1.0 * air_rew,
            "stand": 0.0 if moving else -0.1 * np.sum((q - self.nominal) ** 2),
        }
        reward = float(sum(rew.values()))

        self.prev_action = a
        fallen = grav[2] > -0.5 or z < 0.35 * self.h_stand    # > 60° gekippt oder Bauch am Boden
        if fallen:
            reward -= 2.0
        truncated = self.steps >= self.max_steps
        info = {"rew": rew, "v": v.copy(), "cmd": cmd.copy(), "contact": contact}
        return self._obs(), reward, bool(fallen), bool(truncated), info

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 480, 640)
        self._renderer.update_scene(self.data, camera=-1)
        return self._renderer.render()


# --------------------------------------------------------------------- Selbsttest
if __name__ == "__main__":
    import time
    env = HexapodEnv(randomize=False, seed=0)
    obs, _ = env.reset()
    assert obs.shape == (C.OBS_DIM,), obs.shape
    print(f"Modell OK: {env.model.nu} Servos, Masse {env.model.body_subtreemass[env.torso_id]:.2f} kg, "
          f"Standhöhe {env.h_stand*1000:.0f} mm")
    for _ in range(150):                                # 3 s nur stehen
        obs, r, term, trunc, info = env.step(np.zeros(C.N_JOINTS))
    z = env.data.qpos[2]
    print(f"Stehtest: Körperhöhe nach 3 s = {z*1000:.0f} mm, Füße am Boden: {int(info['contact'].sum())}/6, "
          f"umgefallen: {term}")
    env = HexapodEnv(randomize=True, seed=1)
    env.reset()
    t, n = time.time(), 0
    while time.time() - t < 3:
        _, _, term, trunc, _ = env.step(env.action_space.sample())
        n += 1
        if term or trunc:
            env.reset()
    print(f"Tempo: {n/3:.0f} Schritte/s pro CPU-Kern ({n/3*C.CONTROL_DT:.0f}x Echtzeit)")
