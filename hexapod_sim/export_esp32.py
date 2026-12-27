"""
Exportiert die trainierte Policy als C-Code für den ESP32-S3.

  python export_esp32.py                       # nimmt runs/latest.zip
  python export_esp32.py --ckpt runs/snap_0050M.zip

Schreibt nach esp32/hexapod_runner/:
  hexapod_policy.h / .c   Netz + Normalisierung (float, ~7k Parameter, < 1 ms auf dem S3)
  hexapod_config.h        Stand-Pose, Skalierung, Gelenkgrenzen, Takt ... aus config.py
"""
import argparse
import os

import numpy as np

import config as C

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "esp32", "hexapod_runner")


def _arr(name, a):
    a = np.asarray(a, dtype=np.float32).ravel()
    body = ",".join(f"{v:.8e}f" for v in a)
    return f"static const float {name}[{a.size}] = {{{body}}};\n"


def write_c(pol, out_dir=OUT):
    os.makedirs(out_dir, exist_ok=True)
    L, n = pol["layers"], pol["norm"]
    sizes = [L[0][0].shape[1]] + [W.shape[0] for W, _ in L]
    assert sizes[0] == C.OBS_DIM and sizes[-1] == C.N_JOINTS, sizes
    maxw = max(sizes)

    with open(os.path.join(out_dir, "hexapod_policy.h"), "w") as f:
        f.write(f"""// Automatisch erzeugt von export_esp32.py ({pol.get('steps', 0)} Trainingsschritte)
#pragma once
#ifdef __cplusplus
extern "C" {{
#endif
#define HEXAPOD_OBS_DIM {C.OBS_DIM}
#define HEXAPOD_ACT_DIM {C.N_JOINTS}
// obs: roh, Aufbau siehe hexapod_config.h. act: [-1, 1] je Gelenk.
void hexapod_policy_run(const float *obs, float *act);
#ifdef __cplusplus
}}
#endif
""")

    with open(os.path.join(out_dir, "hexapod_policy.c"), "w") as f:
        f.write(f"// Automatisch erzeugt von export_esp32.py, nicht von Hand ändern\n"
                f'#include <math.h>\n#include "hexapod_policy.h"\n\n')
        f.write(_arr("OBS_MEAN", n["mean"]))
        f.write(_arr("OBS_INVSTD", 1.0 / np.sqrt(n["var"] + n["eps"])))
        f.write(f"#define OBS_CLIP {n['clip']:.6f}f\n#define NLAYERS {len(L)}\n#define MAXW {maxw}\n")
        for i, (W, b) in enumerate(L):
            f.write(_arr(f"W{i}", W) + _arr(f"B{i}", b))
        f.write(f"static const int SIZES[NLAYERS + 1] = {{{','.join(map(str, sizes))}}};\n")
        f.write("static const float *const WS[NLAYERS] = {" + ",".join(f"W{i}" for i in range(len(L))) + "};\n")
        f.write("static const float *const BS[NLAYERS] = {" + ",".join(f"B{i}" for i in range(len(L))) + "};\n")
        f.write("""
void hexapod_policy_run(const float *obs, float *act) {
    float a[MAXW], b[MAXW];
    for (int i = 0; i < HEXAPOD_OBS_DIM; i++) {
        float x = (obs[i] - OBS_MEAN[i]) * OBS_INVSTD[i];
        a[i] = x > OBS_CLIP ? OBS_CLIP : (x < -OBS_CLIP ? -OBS_CLIP : x);
    }
    float *in = a, *out = b;
    for (int l = 0; l < NLAYERS; l++) {
        const int ni = SIZES[l], no = SIZES[l + 1];
        const float *W = WS[l];
        for (int o = 0; o < no; o++) {
            float s = BS[l][o];
            const float *w = W + o * ni;
            for (int k = 0; k < ni; k++) s += w[k] * in[k];
            out[o] = (l < NLAYERS - 1) ? tanhf(s) : s;
        }
        float *t = in; in = out; out = t;
    }
    for (int i = 0; i < HEXAPOD_ACT_DIM; i++)
        act[i] = in[i] > 1.f ? 1.f : (in[i] < -1.f ? -1.f : in[i]);
}
""")

    def carr(name, vals, typ="float"):
        return f"static const {typ} {name}[{len(vals)}] = {{{', '.join(f'{v:.5f}f' for v in vals)}}};\n"

    with open(os.path.join(out_dir, "hexapod_config.h"), "w") as f:
        f.write(f"""// Automatisch erzeugt aus config.py: muss zur Simulation passen
#pragma once
#define CONTROL_DT {C.CONTROL_DT}f
#define GAIT_FREQ {C.GAIT_FREQ}f
#define SERVO_US_PER_RAD {C.SERVO_US_PER_RAD:.3f}f
#define SERVO_CENTER_US {C.SERVO_CENTER_US:.1f}f
#define SERVO_SPEED {C.SERVO_SPEED}f
// Gelenk-Reihenfolge: {', '.join(f'{l}_coxa/femur/tibia' for l in C.LEG_NAMES)}
// Observation: [0..2] Schwerkraft im Körper-Frame (Einheitsvektor, steht: 0,0,-1)
//              [3..5] Gyro rad/s   [6..8] Kommando vx,vy,wz   [9..10] sin,cos Takt
//              [11..28] letzte Aktion
""")
        f.write(carr("NOMINAL", C.nominal_vector()))
        f.write(carr("ACTION_SCALE", C.per_joint(C.ACTION_SCALE)))
        f.write(carr("JOINT_MIN", C.per_joint(C.JOINT_MIN)))
        f.write(carr("JOINT_MAX", C.per_joint(C.JOINT_MAX)))
        f.write("// Gelenkwinkel bei SERVO_CENTER_US\n")
        f.write(carr("SERVO_ZERO", C.per_joint(C.SERVO_ZERO)))
        f.write(f"static const float CMD_MAX[3] = {{{C.CMD_VX[1]}f, {C.CMD_VY[1]}f, {C.CMD_WZ[1]}f}};\n")
        f.write(f"static const float CMD_MIN[3] = {{{C.CMD_VX[0]}f, {C.CMD_VY[0]}f, {C.CMD_WZ[0]}f}};\n")
    return sizes


def main():
    from policy_np import forward, load_policy
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(HERE, "runs", "latest.zip"))
    a = ap.parse_args()
    pol, model = load_policy(a.ckpt, a.ckpt.replace(".zip", "_vecnorm.pkl"))
    sizes = write_c(pol)

    # Gegenprobe: numpy-Rechnung == PyTorch-Policy (deterministisch)
    import pickle
    with open(a.ckpt.replace(".zip", "_vecnorm.pkl"), "rb") as f:
        vn = pickle.load(f)
    rng = np.random.default_rng(0)
    err = 0.0
    for _ in range(200):
        obs = rng.normal(0, 1, C.OBS_DIM).astype(np.float32)
        ref, _ = model.predict(vn.normalize_obs(obs), deterministic=True)
        err = max(err, float(np.abs(forward(pol, obs) - ref).max()))
    print(f"Netz {' -> '.join(map(str, sizes))}, {pol['steps']/1e6:.2f} M Schritte, "
          f"max. Abweichung numpy/torch: {err:.2e}")
    print(f"C-Code geschrieben nach {OUT}")


if __name__ == "__main__":
    main()
