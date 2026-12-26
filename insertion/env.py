"""RAM-like card insertion in MuJoCo. Success is read from the physics state, never from the policy."""
import mujoco
import numpy as np

CARD = (0.020, 0.002, 0.010)   # half sizes (m): length, thickness, height
CLEARANCE = 0.0003             # gap on each side of the card (m)
DEPTH_GOAL = 0.003             # how far the card must sit inside the slot (m)
FORCE_LIMIT = 30.0             # above this the part counts as damaged (N)
SUBSTEPS = 20                  # physics steps per control step (0.5 ms each)

def _xml():
    hx, hy, hz = CARD
    gx, gy, w = hx + CLEARANCE, hy + CLEARANCE, 0.004
    walls = [(0, gy + w, gx + 2*w, w), (0, -gy - w, gx + 2*w, w),   # long walls
             (gx + w, 0, w, gy), (-gx - w, 0, w, gy)]               # end walls
    socket = "".join(f'<geom type="box" pos="{x} {y} -0.003" size="{a} {b} 0.003"/>' for x, y, a, b in walls)
    return f"""<mujoco>
  <option timestep="0.0005" gravity="0 0 0" integrator="implicitfast"/>
  <default><geom friction="0.3" solref="0.002 1" solimp="0.95 0.99 0.0001"/></default>
  <worldbody>
    {socket}
    <body name="card" pos="0 0 {hz + 0.005}">
      <joint name="x" type="slide" axis="1 0 0" damping="30"/>
      <joint name="y" type="slide" axis="0 1 0" damping="30"/>
      <joint name="z" type="slide" axis="0 0 1" damping="60"/>
      <joint name="yaw" type="hinge" axis="0 0 1" damping="0.05"/>
      <geom name="card" type="box" size="{hx} {hy} {hz}" mass="0.05"/>
    </body>
  </worldbody>
  <actuator>
    <position joint="x" kp="3000"/><position joint="y" kp="3000"/>
    <position joint="z" kp="2000"/><position joint="yaw" kp="2"/>
  </actuator>
</mujoco>"""

class InsertionEnv:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string(_xml())
        self.data = mujoco.MjData(self.model)

    def reset(self, pos_error, yaw_error, seed=0):
        """pos_error (x, y) and yaw_error are how wrong the camera estimate of the slot is."""
        mujoco.mj_resetData(self.model, self.data)
        self.rng = np.random.default_rng(seed)
        self.peak_force = 0.0
        # The slot is at the origin, so the camera's estimate of it is just the error.
        self.estimate = np.array([pos_error[0], pos_error[1], yaw_error])
        x, y, yaw = self.estimate
        self.data.qpos[:] = [x, y, 0, yaw]
        self.data.ctrl[:] = [x, y, 0, yaw]
        mujoco.mj_forward(self.model, self.data)

    def step(self, x, y, z, yaw):
        """Command a target. z is relative to the start height. Returns what a robot could sense."""
        self.data.ctrl[:] = [x, y, z, yaw]
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
            self.peak_force = max(self.peak_force, self._contact_force())
        force_z = -self.data.actuator_force[2] + self.rng.normal(0, 0.2)   # noisy push force
        return self.data.qpos.copy(), force_z

    def _contact_force(self):
        total, f = np.zeros(3), np.zeros(6)
        for i in range(self.data.ncon):
            mujoco.mj_contactForce(self.model, self.data, i, f)
            total += self.data.contact[i].frame.reshape(3, 3).T @ f[:3]
        return float(np.linalg.norm(total))

    def depth(self):
        """Distance of the card's bottom face below the top of the socket (m)."""
        return -(0.005 + self.data.qpos[2])

    def success(self):
        x, y = self.data.qpos[:2]
        inside = abs(x) < 2*CLEARANCE and abs(y) < 2*CLEARANCE
        return bool(inside and self.depth() >= DEPTH_GOAL and self.peak_force <= FORCE_LIMIT)
