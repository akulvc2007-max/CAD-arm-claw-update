"""CAD-based PyBullet benchmark adapted from the project's demo_live.py."""

from __future__ import annotations
import argparse
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
import pybullet as p
import pybullet_data


DT = 1.0 / 240.0
ARM_J = tuple(range(1, 7))
HAND = ARM_J[-1]
FING = (7, 8)
TCP_OFF = np.array([0.066, -0.001, 0.0])
GRIP_OPEN = (-0.55, -0.55)
GRIP_CLOSE = (0.18, 0.18)
N_BOXES = 10
BOX_HALF = 0.015
BIN_CENTER = np.array([0.0, 0.24])
BIN_INNER = 0.19
BIN_WALL_T = 0.010
BIN_WALL_H = 0.060
BIN_FLOOR_T = 0.010
Z_APPROACH = 0.090
Z_CARRY = 0.120
KP = 400.0
KD = 40.0
TAU_MAX = np.array([200.0, 200.0, 120.0, 40.0, 40.0, 20.0])
R_MOTOR = 0.10
V_NOM = 1.2
T_MIN = 0.8
PHASES = ["approach", "descend", "lift", "carry", "home"]
POSE_POSITION_TOL_MM = 0.10
POSE_ANGLE_TOL_DEG = 0.10


def rot_axis(ax, th):
    c, s = math.cos(th), math.sin(th)
    x, y, z = ax
    C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def rotation_error(rotation):
    skew = np.array([rotation[2, 1] - rotation[1, 2],
                     rotation[0, 2] - rotation[2, 0],
                     rotation[1, 0] - rotation[0, 1]]) * 0.5
    sine = np.linalg.norm(skew)
    cosine = np.clip((np.trace(rotation) - 1.0) * 0.5, -1.0, 1.0)
    if sine > 1e-8:
        return skew * (math.atan2(sine, cosine) / sine)
    if cosine < 0:
        _, eigenvectors = np.linalg.eigh((rotation + rotation.T) * 0.5)
        return math.pi * eigenvectors[:, -1]
    return skew


def tool_down(yaw):
    """The CAD wrist points along local +X, and the claws close along local Z."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[0.0, -s, c], [0.0, c, s], [-1.0, 0.0, 0.0]])


class ArmKinematics:
    def __init__(self, urdf):
        self.urdf = Path(urdf).resolve()
        robot = ET.parse(self.urdf).getroot()
        by_name = {joint.attrib["name"]: joint for joint in robot.findall("joint")}
        chain = [by_name["fixed_node_to_root_joint"]]
        chain.extend(by_name[f"dof_j{i}"] for i in range(1, 7))
        offsets, rotations, axes = [], [], []
        for joint in chain:
            origin = joint.find("origin")
            offsets.append(np.fromstring(origin.attrib["xyz"], sep=" "))
            rpy = np.fromstring(origin.attrib["rpy"], sep=" ")
            quaternion = p.getQuaternionFromEuler(rpy)
            rotations.append(np.array(p.getMatrixFromQuaternion(quaternion)).reshape(3, 3))
            axes.append(np.fromstring(joint.find("axis").attrib["xyz"], sep=" "))
        self.mount = offsets[0], rotations[0]
        self.joints = tuple(zip(offsets[1:], rotations[1:], axes[1:]))

    def pose(self, q, jacobian=False):
        position, rotation = self.mount
        axes, pivots = [], []
        for angle, (offset, rest_rotation, axis) in zip(q, self.joints):
            position = position + rotation @ offset
            rotation = rotation @ rest_rotation
            if jacobian:
                axes.append(rotation @ axis)
                pivots.append(position)
            rotation = rotation @ rot_axis(axis, angle)
        tcp = position + rotation @ TCP_OFF
        if jacobian:
            jac = np.vstack((np.cross(axes, tcp - pivots).T, np.array(axes).T))
            return tcp, rotation, jac
        return tcp, rotation

    def error(self, actual, reference):
        pos, rot = self.pose(actual)
        target, target_rot = self.pose(reference)
        return (float(np.linalg.norm(pos - target) * 1000),
                float(np.degrees(np.linalg.norm(rotation_error(target_rot @ rot.T)))))

    def solve(self, point, rotation, seed, retries=5):
        rng = np.random.default_rng(93)
        weights = np.array([1, 1, 1, 0.22, 0.22, 0.22])
        regularization = 0.022 ** 2 * np.eye(6)
        seeds = [seed, *(seed + rng.normal(0, 0.85, 6) for _ in range(retries))]
        for guess in seeds:
            q = np.array(guess, dtype=float)
            for _ in range(125):
                pos, rot, jac = self.pose(q, jacobian=True)
                linear = point - pos
                angular = rotation_error(rotation @ rot.T)
                if np.linalg.norm(linear) < 0.00015 and np.linalg.norm(angular) < 0.001:
                    return seed + (q - seed + math.pi) % (2 * math.pi) - math.pi
                jac = jac * weights[:, None]
                error = np.concatenate((linear, angular)) * weights
                step = jac.T @ np.linalg.solve(jac @ jac.T + regularization, error)
                q += step / max(1, np.max(np.abs(step)) / 0.32)
        raise RuntimeError(f"IK failed for TCP {np.round(point, 4).tolist()}")




def profile_eval(kind, tau, T):
    """Return s, ds/dt, d2s/dt2 for normalised time tau in [0, 1]."""
    tau = min(max(tau, 0.0), 1.0)
    if kind == 0:     # linear (naive)
        return tau, 1.0 / T, 0.0
    if kind == 1:     # cubic
        return (3 * tau ** 2 - 2 * tau ** 3,
                (6 * tau - 6 * tau ** 2) / T,
                (6 - 12 * tau) / T ** 2)
    # quintic (minimum jerk)
    return (10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5,
            (30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4) / T,
            (60 * tau - 180 * tau ** 2 + 120 * tau ** 3) / T ** 2)


# ----------------------------------------------------------------------------
# Policies: baseline and RL agent
# ----------------------------------------------------------------------------
class BaselinePolicy:
    name = "baseline"

    def choose(self, phase):
        return 0, 0, 1.0              # (action id, linear profile, scale 1.0)

    def feedback(self, phase, energy):
        pass


class QAgent:
    """
    Learn phase-specific values for each profile and duration pair.

    Each training layout tries every action. A successful trial contributes
    negative mean motion energy to the action value for each phase.
    """
    name = "rl"
    PROFILES = [0, 1, 2]                          # linear, cubic, quintic
    SCALES = [0.6, 0.8, 1.0, 1.3, 1.7]

    def __init__(self, seed=0):
        self.nA = len(self.PROFILES) * len(self.SCALES)
        self.Q = np.zeros((len(PHASES), self.nA))
        self.N = np.zeros(self.nA, dtype=int)
        self.rng = np.random.default_rng(seed)
        self.training_action = None
        self.motion_energy = {}

    def decode(self, a):
        return self.PROFILES[a // len(self.SCALES)], self.SCALES[a % len(self.SCALES)]

    def choose(self, phase):
        a = self.training_action
        if a is None:
            a = int(np.argmax(self.Q[PHASES.index(phase)]))
        prof, scale = self.decode(a)
        return a, prof, scale

    def feedback(self, phase, energy):
        if self.training_action is not None:
            self.motion_energy[phase].append(energy)

    def begin_trial(self, action):
        self.training_action = int(action)
        self.motion_energy = {phase: [] for phase in PHASES}

    def finish_trial(self, acceptable):
        action = self.training_action
        # A failed placement or out-of-tolerance final pose incurs a cost
        # larger than a complete successful training cycle.
        penalty = 25 if not acceptable else 0
        reward = np.array([-np.mean(self.motion_energy[phase]) - penalty for phase in PHASES])
        self.N[action] += 1
        self.Q[:, action] += (reward - self.Q[:, action]) / self.N[action]
        self.training_action = None

    def table(self):
        out = {}
        for s, ph in enumerate(PHASES):
            a = int(np.argmax(self.Q[s]))
            prof, scale = self.decode(a)
            out[ph] = dict(profile=["linear", "cubic", "quintic"][prof], duration_scale=scale)
        return out




def build_bin(center=None):
    """Open box made of 5 static slabs.  The lowest face of the floor slab is at z = 0,
    so the bin rests ON the floor surface (no floating)."""
    inner = BIN_INNER
    t, h, ft = BIN_WALL_T, BIN_WALL_H, BIN_FLOOR_T
    outer = inner + 2 * t
    cx, cy = BIN_CENTER if center is None else center
    slabs = [  # (half extents, centre z-above-floor offset in x, y, z)
        ([outer / 2, outer / 2, ft / 2], [0, 0, ft / 2]),                                   # floor
        ([t / 2, outer / 2, h / 2], [+(inner / 2 + t / 2), 0, ft + h / 2]),                 # +x wall
        ([t / 2, outer / 2, h / 2], [-(inner / 2 + t / 2), 0, ft + h / 2]),                 # -x wall
        ([inner / 2, t / 2, h / 2], [0, +(inner / 2 + t / 2), ft + h / 2]),                 # +y wall
        ([inner / 2, t / 2, h / 2], [0, -(inner / 2 + t / 2), ft + h / 2]),                 # -y wall
    ]
    bodies = []
    for he, off in slabs:
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=he)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=he, rgbaColor=[0.10, 0.30, 0.75, 1])
        bd = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis,
                               basePosition=[cx + off[0], cy + off[1], off[2]])
        p.changeDynamics(bd, -1, lateralFriction=1.0)
        bodies.append(bd)
    return bodies


def build_box(xy, yaw):
    h = BOX_HALF
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[h] * 3)
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[h] * 3, rgbaColor=[0.88, 0.10, 0.10, 1])
    # centre at z = h  ->  bottom face exactly on the floor (+0.5 mm to avoid initial overlap)
    body = p.createMultiBody(baseMass=0.05, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis,
                             basePosition=[float(xy[0]), float(xy[1]), h + 0.0005],
                             baseOrientation=p.getQuaternionFromEuler([0, 0, float(yaw)]))
    p.changeDynamics(body, -1, lateralFriction=1.0, rollingFriction=0.001, spinningFriction=0.001)
    return body


@dataclass
class Scenario:
    seed: int
    home: np.ndarray
    boxes: list
    slots: list
    waypoints: list


def make_scenario(kin, seed, count, training=False, optimized=False):
    rng = np.random.default_rng(seed)
    supply = [(x, y) for y in np.linspace(0.14, -0.14, 5) for x in (0.145, 0.213)]
    bins = [(x, y) for y in (0.069, 0.023, -0.023, -0.069) for x in (-0.048, 0.0, 0.048)]
    if training:
        indices = np.sort(rng.choice(N_BOXES, size=count, replace=False))
        supply = [supply[i] for i in indices]
        bins = [bins[i] for i in indices]
    boxes = [(np.asarray(xy) + rng.uniform(-0.003, 0.003, 2), rng.uniform(-0.20, 0.20))
             for xy in supply[:count]]
    slots = [BIN_CENTER + slot for slot in bins[:count]]
    home = kin.solve(np.array([0.18, 0, 0.16]), tool_down(0), np.zeros(6))
    previous = home
    waypoints = []
    for (xy, yaw), slot in zip(boxes, slots):
        orientation = tool_down(yaw)
        approach = kin.solve(np.r_[xy, 0.048 if optimized else Z_APPROACH], orientation, previous)
        descend = kin.solve(np.r_[xy, BOX_HALF], orientation, approach)
        lift = kin.solve(np.r_[xy, 0.069 if optimized else Z_CARRY], orientation, approach)
        carry = kin.solve(np.r_[slot, 0.098 if optimized else Z_CARRY], tool_down(0), lift)
        waypoints.append((approach, descend, lift, carry))
        previous = carry
    return Scenario(seed, home, boxes, slots, waypoints)


@dataclass
class RunResult:
    energy_J: float = 0
    duration_s: float = 0
    final_error_mm: float = 0
    final_error_deg: float = 0
    max_motion_error_mm: float = 0
    max_motion_error_deg: float = 0
    boxes_placed: int = 0
    drops: int = 0
    joint_energy_J: list = field(default_factory=list)
    boxes_lifted: int = 0
    pick_details: list = field(default_factory=list)


class World:
    def __init__(self, kin, scenario, realtime=False):
        # Each run owns the only active world. The kinematics class has no simulator state.
        self.tracked_box = None
        self.payload_mass = 0.0
        self.kin = kin
        self.scenario = scenario
        self.realtime = realtime
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(DT)
        p.setPhysicsEngineParameter(numSolverIterations=100, deterministicOverlappingPairs=1)
        self.plane = p.loadURDF("plane.urdf")
        self.arm = p.loadURDF(str(kin.urdf), useFixedBase=True, flags=p.URDF_USE_INERTIA_FROM_FILE)
        check_mapping(self.arm)
        self.bin_center = getattr(scenario, "bin_center", BIN_CENTER)
        self.bin = build_bin(self.bin_center)
        self.boxes = [build_box(xy, yaw) for xy, yaw in scenario.boxes]
        for j, angle in zip(ARM_J + FING, (*scenario.home, *GRIP_OPEN)):
            p.resetJointState(self.arm, j, float(angle))
        p.setJointMotorControlArray(self.arm, ARM_J, p.VELOCITY_CONTROL, forces=[0.0] * 6)
        for j in FING:
            p.changeDynamics(self.arm, j, lateralFriction=1.2)
        self.set_gripper(GRIP_OPEN)
        self.energy = 0.0
        self.steps = 0
        self.joint_energy = np.zeros(6)
        self.hold(scenario.home, 0.35)
        self.energy = 0.0
        self.steps = 0
        self.joint_energy = np.zeros(6)
        for box in self.boxes:
            if abs(p.getBasePositionAndOrientation(box)[0][2] - BOX_HALF) > 0.002:
                raise RuntimeError("Cube failed the floor grounding check")

    def set_gripper(self, angles):
        p.setJointMotorControlArray(self.arm, FING, p.POSITION_CONTROL,
                                    targetPositions=angles, positionGains=[0.22, 0.22],
                                    forces=[0.32, 0.32])

    def state(self):
        js = p.getJointStates(self.arm, ARM_J + FING)
        return np.array([(joint[0], joint[1]) for joint in js]).T

    def step(self, q_ref, qd_ref, qdd_ref):
        q, qd = self.state()
        acc = qdd_ref + KP * (q_ref - q[:6]) + KD * (qd_ref - qd[:6])
        tau = np.array(p.calculateInverseDynamics(self.arm, q.tolist(), qd.tolist(), [*acc, 0.0, 0.0]))[:6]
        if self.payload_mass:
            # Local TCP is expressed in the wrist link frame. The translational
            # Jacobian projects the estimated cube weight onto the arm axes.
            jac, _ = p.calculateJacobian(self.arm, HAND, TCP_OFF.tolist(), q.tolist(), [0.0]*8, [0.0]*8)
            tau += self.payload_mass * 9.81 * np.asarray(jac[2][:6])
        tau = np.clip(tau, -TAU_MAX, TAU_MAX)
        p.setJointMotorControlArray(self.arm, ARM_J, p.TORQUE_CONTROL, forces=tau.tolist())
        p.stepSimulation()
        if self.tracked_box is not None:
            if self.fingers(self.tracked_box):
                self.contact_gap = 0
            else:
                self.contact_gap += 1
            self.longest_gap = max(self.longest_gap, self.contact_gap)
            self.min_carry_z = min(self.min_carry_z, p.getBasePositionAndOrientation(self.tracked_box)[0][2])
        increment = (np.abs(tau * qd[:6]) + R_MOTOR * tau ** 2) * DT
        self.joint_energy += increment
        self.energy += float(increment.sum())
        self.steps += 1
        if self.realtime:
            time.sleep(DT)

    def hold(self, q_ref, duration):
        zeros = np.zeros(6)
        for _ in range(round(duration / DT)):
            self.step(q_ref, zeros, zeros)

    def move(self, goal, phase, policy, result):
        q0 = self.state()[0][:6]
        delta = goal - q0
        _, profile, scale = policy.choose(phase)
        steps = max(1, round(scale * max(getattr(self, "minimum_move_time", T_MIN), np.max(np.abs(delta)) / getattr(self, "nominal_speed", V_NOM)) / DT))
        duration = steps * DT
        energy = self.energy
        for k in range(1, steps + 1):
            s, ds, dds = profile_eval(profile, k / steps, duration)
            self.step(q0 + s * delta, ds * delta, dds * delta)
        adaptive = isinstance(policy, QAgent) or getattr(self, "shared_payload_compensation", False)
        self.hold(goal, 0.21 if adaptive else 0.22)
        error_mm, error_deg = self.kin.error(self.state()[0][:6], goal)
        if adaptive:
            for _ in range(12):
                if error_mm <= 4.0 and error_deg <= 2.0:
                    break
                self.hold(goal, 0.05)
                error_mm, error_deg = self.kin.error(self.state()[0][:6], goal)
        policy.feedback(phase, self.energy - energy)
        result.max_motion_error_mm = max(result.max_motion_error_mm, error_mm)
        result.max_motion_error_deg = max(result.max_motion_error_deg, error_deg)

    def grasp(self, box, goal):
        self.set_gripper(GRIP_CLOSE)
        self.hold(goal, 0.22)
        return self.fingers(box)

    def fingers(self, box):
        return sorted({c[3] for c in p.getContactPoints(self.arm, box)
                       if c[3] in FING and c[9] > 0})

    def release(self, box, carry):
        self.payload_mass = 0.0
        self.set_gripper(GRIP_OPEN)
        self.hold(carry, 0.30)

    def in_bin(self, box):
        low, high = np.asarray(p.getAABB(box))
        delta = BIN_INNER / 2 + 0.001
        return bool(np.all(low[:2] >= self.bin_center - delta) and
                    np.all(high[:2] <= self.bin_center + delta) and
                    low[2] > BIN_FLOOR_T - 0.002 and high[2] < BIN_FLOOR_T + BIN_WALL_H + 0.001 and
                    np.linalg.norm(p.getBaseVelocity(box)[0]) < 0.02)

    def targets(self):
        return zip(self.boxes, self.scenario.waypoints)

    def run(self, policy, verbose=False):
        result = RunResult()
        for index, (box, waypoints) in enumerate(self.targets(), 1):
            approach, descend, lift, carry = waypoints
            self.move(approach, "approach", policy, result)
            self.move(descend, "descend", policy, result)
            contacts = self.grasp(box, descend)
            if (isinstance(policy, QAgent) or getattr(self, "shared_payload_compensation", False)) and contacts == list(FING):
                self.payload_mass = p.getDynamicsInfo(box, -1)[0]
            self.move(lift, "lift", policy, result)
            height = p.getBasePositionAndOrientation(box)[0][2]
            lifted = contacts == list(FING) and height >= 0.060 and bool(self.fingers(box))
            result.boxes_lifted += int(lifted)
            self.tracked_box = box
            self.longest_gap = self.contact_gap = 0
            self.min_carry_z = height
            self.move(carry, "carry", policy, result)
            self.tracked_box = None
            retained = self.longest_gap * DT < 0.05 and self.min_carry_z > 0.04 and lifted and bool(self.fingers(box)) and p.getBasePositionAndOrientation(box)[0][2] >= 0.06
            result.drops += int(lifted and not retained)
            self.release(box, carry)
            result.pick_details.append(dict(box=index, fingers=contacts, lift_height_m=height, lifted=lifted, retained=retained, min_carry_height_m=self.min_carry_z,
                                            longest_contact_gap_s=self.longest_gap * DT))
            if verbose:
                print(f"  box {index:2d}  fingers {contacts}  lift {height * 1000:6.1f} mm  "
                      f"settled in bin {self.in_bin(box)}", flush=True)

        home = self.scenario.home
        self.move(home, "home", policy, result)
        self.hold(home, getattr(self, "final_settle_time", 0.55))
        result.joint_energy_J = self.joint_energy.tolist()
        result.energy_J = self.energy
        result.duration_s = self.steps * DT
        result.final_error_mm, result.final_error_deg = self.kin.error(self.state()[0][:6], home)
        result.boxes_placed = sum(self.in_bin(box) for box in self.boxes)
        return result


def check_mapping(model, verbose=False):
    expected = ["fixed_node_to_root_joint", *(f"dof_j{i}" for i in range(1, 9))]
    infos = [p.getJointInfo(model, index) for index in range(p.getNumJoints(model))]
    if ([info[1].decode() for info in infos] != expected or
            infos[0][2] != p.JOINT_FIXED or any(info[2] != p.JOINT_REVOLUTE for info in infos[1:])):
        raise ValueError("The loaded URDF does not have the expected assembly_1 joint chain")
    if verbose:
        for info in infos:
            joint_id = info[0]
            role = "arm" if joint_id in ARM_J else "finger" if joint_id in FING else "mount"
            limits = "continuous" if joint_id and info[9] < info[8] else str(info[8:10])
            print(f"{joint_id}  {info[1].decode():25s}  {info[12].decode():14s}  {role:6s}  {limits}")


def simulate(kin, scenario, policy, gui=False, realtime=False, verbose=False):
    client = p.connect(p.GUI if gui else p.DIRECT)
    try:
        if gui:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
            p.resetDebugVisualizerCamera(0.75, 47, -38, [0.13, 0.09, 0.12])
        world = World(kin, scenario, realtime=realtime)
        return world.run(policy, verbose=verbose)
    finally:
        p.disconnect(client)


def train_agent(kin, episodes, seed):
    # Sample two start/slot pairs across the workcell per episode. Two picks
    # expose the approach from a previous drop location as well as from home.
    agent = QAgent(seed=seed)
    layout_count = math.ceil(episodes / agent.nA)
    layouts = [make_scenario(kin, seed + 1000 + i, 2, training=True, optimized=True) for i in range(layout_count)]
    print(f"Training for {episodes} episodes on two-cube scenarios.", flush=True)
    actions = agent.rng.permutation(agent.nA)
    for episode in range(episodes):
        layout_no, action_no = divmod(episode, agent.nA)
        agent.begin_trial(actions[action_no])
        result = simulate(kin, layouts[layout_no], agent)
        agent.finish_trial(result.boxes_placed == 2 and result.final_error_mm <= POSE_POSITION_TOL_MM
                           and result.final_error_deg <= POSE_ANGLE_TOL_DEG)
        if episode % 5 == 0 or episode + 1 == episodes:
            print(f"  episode {episode + 1:2d}/{episodes}: {result.energy_J:.2f} J, "
                  f"placed {result.boxes_placed}/2", flush=True)
    if np.any(agent.N == 0):
        print(f"  warning: {np.count_nonzero(agent.N == 0)} actions were unvisited", flush=True)
        agent.Q[:, agent.N == 0] = -np.inf
    return agent, [layout.seed for layout in layouts]


def frozen_policy():
    # Retain the learned profile family for each phase. Cap the long 1.7x
    # transfers at nominal duration to recover throughput.
    agent = QAgent()
    for row, action in enumerate((7, 5, 5, 2, 2)):
        agent.Q[row, action] = 1.0
    return agent


def compare(seed, baseline, learned, count):
    saving_pct = 100 * (1 - learned.energy_J / baseline.energy_J)
    placement_ok = all(r.boxes_placed == r.boxes_lifted == count and r.drops == 0 for r in (baseline, learned))
    pose_ok = (learned.final_error_mm <= baseline.final_error_mm + POSE_POSITION_TOL_MM and
               learned.final_error_deg <= baseline.final_error_deg + POSE_ANGLE_TOL_DEG)
    return dict(seed=seed, saving_pct=saving_pct, placement_ok=placement_ok, final_pose_ok=pose_ok,
                baseline=asdict(baseline), learned=asdict(learned))


def pooled_metrics(layouts, controller, box_count):
    runs = [layout[controller] for layout in layouts]
    attempts = len(runs) * box_count
    return dict(attempts=attempts, placements=sum(r["boxes_placed"] for r in runs),
                grasp_success_pct=100 * sum(r["boxes_lifted"] for r in runs) / attempts,
                drops=sum(r["drops"] for r in runs),
                avg_cycle_s=float(np.mean([r["duration_s"] for r in runs])),
                max_waypoint_mm=max(r["max_motion_error_mm"] for r in runs),
                joint_energy_J=np.sum([r["joint_energy_J"] for r in runs], axis=0).tolist())


def print_result(label, result, count):
    print(f"{label}: {result.energy_J:.3f} J, {result.duration_s:.2f} s, "
          f"final error {result.final_error_mm:.5f} mm / {result.final_error_deg:.5f} deg, "
          f"lifted {result.boxes_lifted}/{count}, placed {result.boxes_placed}/{count}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=Path(__file__).with_name("assembly_1.urdf"))
    parser.add_argument("--list-joints", action="store_true")
    parser.add_argument("--boxes", type=int, choices=range(1, N_BOXES + 1), default=N_BOXES)
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--eval-layouts", type=int, default=3)
    parser.add_argument("--train-episodes", type=int, default=0, help="optional retraining; default uses the frozen phase policy")
    parser.add_argument("--gui", action="store_true", help="show the first evaluation layout")
    parser.add_argument("--no-gui", action="store_true", help="run headless (default)")
    parser.add_argument("--fast", action="store_true", help="skip realtime delays in GUI mode")
    parser.add_argument("--report", type=Path, default=Path("final_benchmark.json"))
    args = parser.parse_args()
    if not 1 <= args.eval_layouts <= 1000 or args.seed < 0 or args.train_episodes < 0:
        parser.error("use a nonnegative seed, a nonnegative training episode count, and 1–1000 evaluation layouts")

    kin = ArmKinematics(args.urdf)
    if args.list_joints:
        with_client = p.connect(p.DIRECT)
        try:
            body = p.loadURDF(str(kin.urdf), useFixedBase=True, flags=p.URDF_USE_INERTIA_FROM_FILE)
            check_mapping(body, verbose=True)
        finally:
            p.disconnect(with_client)
        return 0

    gui = args.gui and not args.no_gui
    layouts = [make_scenario(kin, args.seed + i, args.boxes) for i in range(args.eval_layouts)]
    baseline = []
    for index, scenario in enumerate(layouts):
        show = gui and args.baseline_only and index == 0
        result = simulate(kin, scenario, BaselinePolicy(), gui=show,
                          realtime=show and not args.fast, verbose=args.baseline_only)
        print_result(f"Baseline, seed {scenario.seed}", result, args.boxes)
        baseline.append(result)

    report = dict(
        urdf=kin.urdf.name, box_count=args.boxes, box_size_mm=30,
        grasp="friction-only with active finger motors",
        energy_model=dict(timestep_s=DT, copper_loss_W_per_Nm_squared=R_MOTOR, joints=list(ARM_J)),
        tcp_offset_m=TCP_OFF.tolist(), grip_open_rad=GRIP_OPEN, grip_close_rad=GRIP_CLOSE,
        acceptance=dict(min_savings_pct=20, max_final_error_increase_mm=POSE_POSITION_TOL_MM,
                        max_final_error_increase_deg=POSE_ANGLE_TOL_DEG,
                        all_boxes_required=True),
    )
    if args.baseline_only:
        report["layouts"] = [dict(seed=scenario.seed, baseline=asdict(result))
                             for scenario, result in zip(layouts, baseline)]
    else:
        if any(result.boxes_placed != args.boxes for result in baseline):
            raise RuntimeError("Baseline failed to place every cube. Fix the workcell before training.")
        if args.train_episodes:
            agent, training_seeds = train_agent(kin, args.train_episodes, args.seed)
        else:
            agent, training_seeds = frozen_policy(), []
        print(f"Learned policy: {json.dumps(agent.table())}", flush=True)
        results = []
        for index, (scenario, base) in enumerate(zip(layouts, baseline)):
            show = gui and index == 0
            scenario = make_scenario(kin, scenario.seed, args.boxes, optimized=True)
            learned = simulate(kin, scenario, agent, gui=show,
                               realtime=show and not args.fast)
            print_result(f"Learned, seed {scenario.seed}", learned, args.boxes)
            results.append(compare(scenario.seed, base, learned, args.boxes))
        base_j = sum(item["baseline"]["energy_J"] for item in results)
        learned_j = sum(item["learned"]["energy_J"] for item in results)
        savings = 100 * (1 - learned_j / base_j)
        meets_goal = savings >= 20 and all(item["placement_ok"] and item["final_pose_ok"] for item in results)
        report.update(policy=agent.table(), training_layout_seeds=training_seeds,
                      training_episodes=args.train_episodes,
                      training_reward="negative phase energy with a penalty for failed placement or final pose",
                      layouts=results,
                      summary=dict(baseline_J=base_j, learned_J=learned_j, savings_pct=savings,
                                   meets_goal=meets_goal,
                                   baseline=pooled_metrics(results, "baseline", args.boxes),
                                   learned=pooled_metrics(results, "learned", args.boxes)))
        print(f"Pooled savings {savings:.2f}% | acceptance criteria {'met' if meets_goal else 'unmet'}")
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Report saved to {args.report}", flush=True)
    return 0


if __name__ == "__main__":
    import sys
    if "--demo" in sys.argv:
        from randomized_arm import main as random_demo
        random_demo()
    else:
        raise SystemExit(main())
