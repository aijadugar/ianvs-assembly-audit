"""Policies see the camera estimate, their own joint positions and the push force. Nothing else."""
import numpy as np

Z_END = -0.0095       # commanded height that leaves the card seated
Z_STEP = 0.0001       # descent per control step (m)

def vision_only(env, steps=600):
    x, y, yaw = env.estimate
    z = 0.0
    for _ in range(steps):
        z = max(Z_END, z - Z_STEP)
        env.step(x, y, z, yaw)

def vision_force(env, steps=600, touch=3.0, max_push=8.0):
    """Push gently; while blocked, search in a widening spiral and wiggle the yaw."""
    x0, y0, yaw0 = env.estimate
    z, angle, radius, k = 0.0, 0.0, 0.0, 0
    x, y, yaw = x0, y0, yaw0
    for _ in range(steps):
        q, force = env.step(x, y, z, yaw)
        blocked = force > touch
        if force < max_push:
            z = max(Z_END, z - Z_STEP)
        else:
            z = min(0.0, z + Z_STEP)
        if blocked and q[2] > -0.0055:          # still at the mouth of the slot
            k += 1
            radius = min(0.004, radius + 0.000008)
            angle += 0.00025 / max(radius, 0.0005)          # constant speed along the spiral
            x, y = x0 + radius*np.cos(angle), y0 + radius*np.sin(angle)
            yaw = yaw0 + 0.04*np.sin(k/15)
        elif not blocked:
            x, y, yaw = q[0], q[1], q[3]                    # follow where the slot guides the card

def blind_search(env, steps=600):
    """Control: the same spiral and wiggle as vision_force, but the force reading is ignored."""
    x0, y0, yaw0 = env.estimate
    z, angle, radius, k = 0.0, 0.0, 0.0, 0
    x, y, yaw = x0, y0, yaw0
    for _ in range(steps):
        q, _ = env.step(x, y, z, yaw)
        z = max(-0.009, z - Z_STEP)                      # -0.009 rests at about 8 N if blocked
        if z < -0.005 and q[2] > -0.0055:                # uses only its own joint position
            k += 1
            radius = min(0.004, radius + 0.000008)
            angle += 0.00025 / max(radius, 0.0005)
            x, y = x0 + radius*np.cos(angle), y0 + radius*np.sin(angle)
            yaw = yaw0 + 0.04*np.sin(k/15)
        elif q[2] <= -0.0055:
            x, y, yaw = q[0], q[1], q[3]

POLICIES = {"vision_only": vision_only, "blind_search": blind_search, "vision_force": vision_force}
