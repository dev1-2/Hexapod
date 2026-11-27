"""Erzeugt das MuJoCo-Modell (MJCF) des Hexapods aus config.py."""
import math
import config as C


def _hex_mesh_vertices(r, h):
    pts = []
    for z in (-h / 2, h / 2):
        for k in range(6):
            a = math.radians(30 + 60 * k)   # Ecken dort, wo die Beine sitzen
            pts += [r * math.cos(a), r * math.sin(a), z]
    return " ".join(f"{v:.5f}" for v in pts)


def build_mjcf():
    h0 = C.stand_height() + 0.01
    legs, acts = [], []
    for name in C.LEG_NAMES:
        yaw = C.LEG_YAW_DEG[name]
        a = math.radians(yaw)
        mx, my = C.MOUNT_R * math.cos(a), C.MOUNT_R * math.sin(a)
        j = [f"{name}_coxa", f"{name}_femur", f"{name}_tibia"]
        legs.append(f"""
      <body name="{name}_coxa" childclass="servo" pos="{mx:.5f} {my:.5f} 0" euler="0 0 {a:.6f}">
        <joint name="{j[0]}" axis="0 0 1" range="{C.JOINT_MIN[0]} {C.JOINT_MAX[0]}"/>
        <geom type="capsule" fromto="0 0 0 {C.COXA_L} 0 0" size="0.012" mass="{C.COXA_MASS}" rgba=".15 .15 .17 1"/>
        <body name="{name}_femur" pos="{C.COXA_L} 0 0">
          <joint name="{j[1]}" axis="0 1 0" range="{C.JOINT_MIN[1]} {C.JOINT_MAX[1]}"/>
          <geom type="capsule" fromto="0 0 0 {C.FEMUR_L} 0 0" size="0.011" mass="{C.FEMUR_MASS}" rgba=".85 .45 .1 1"/>
          <body name="{name}_tibia" pos="{C.FEMUR_L} 0 0">
            <joint name="{j[2]}" axis="0 1 0" range="{C.JOINT_MIN[2]} {C.JOINT_MAX[2]}"/>
            <geom type="capsule" fromto="0 0 0 {C.TIBIA_L - C.FOOT_R} 0 0" size="0.008" mass="{C.TIBIA_MASS}" rgba=".2 .2 .22 1"/>
            <geom name="{name}_foot" type="sphere" pos="{C.TIBIA_L - C.FOOT_R} 0 0" size="{C.FOOT_R}" mass="0.005" rgba=".1 .1 .1 1" condim="3"/>
          </body>
        </body>
      </body>""")
        for jn in j:
            idx = j.index(jn)
            acts.append(
                f'<position name="{jn}" joint="{jn}" kp="{C.SERVO_KP}" kv="{C.SERVO_KV}" '
                f'forcerange="-{C.SERVO_TORQUE} {C.SERVO_TORQUE}" ctrlrange="{C.JOINT_MIN[idx]} {C.JOINT_MAX[idx]}"/>')

    return f"""<mujoco model="hexapod">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{C.PHYS_DT}" integrator="implicitfast"/>
  <default>
    <geom contype="2" conaffinity="1" friction="1.0 0.005 0.0001"/>
    <default class="servo">
      <joint damping="0.05" armature="{C.SERVO_ARMATURE}" frictionloss="0.02"/>
    </default>
  </default>
  <asset>
    <mesh name="hexbody" vertex="{_hex_mesh_vertices(C.BODY_R, C.BODY_THICK)}"/>
    <texture name="grid" type="2d" builtin="checker" rgb1=".22 .24 .27" rgb2=".18 .2 .23" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="8 8" reflectance=".15"/>
    <texture name="sky" type="skybox" builtin="gradient" rgb1=".35 .45 .6" rgb2=".05 .05 .1" width="512" height="512"/>
  </asset>
  <visual><global offwidth="1080" offheight="1920"/></visual>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" diffuse=".9 .9 .9"/>
    <geom name="floor" type="plane" size="0 0 0.05" material="grid" contype="1" conaffinity="1"/>
    <body name="torso" pos="0 0 {h0:.4f}">
      <freejoint name="root"/>
      <site name="imu" pos="0 0 0"/>
      <geom name="torso" type="mesh" mesh="hexbody" mass="{C.BODY_MASS}" rgba=".05 .35 .15 1"/>
      <geom type="box" pos="0.07 0 {C.BODY_THICK/2}" size="0.012 0.03 0.004" mass="0" rgba=".9 .9 .9 1" contype="0" conaffinity="0"/>
      <body name="payload" pos="0 0 {C.BODY_THICK/2 + C.CAN_H/2:.4f}">
        <geom name="can" type="cylinder" size="{C.CAN_R} {C.CAN_H/2}" mass="0.40" rgba=".75 .1 .1 1"/>
      </body>{''.join(legs)}
    </body>
  </worldbody>
  <actuator>
    {chr(10).join('    ' + a for a in acts)}
  </actuator>
</mujoco>
"""


if __name__ == "__main__":
    print(build_mjcf())
