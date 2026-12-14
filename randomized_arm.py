"""Randomized friction-only benchmark. Run --help for experiment and demo modes."""
import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import numpy as np
import pybullet as p
import arm6dof_energy_rl as core

ROOT = Path(__file__).resolve().parent
HOME_XY = np.array([0.18, 0.0])
TRAIN = tuple(range(301, 307))
TEST = tuple(range(7201, 7206))
ACTIONS = [(0, 1.0), (1, 0.8), (1, 1.2)]
RMIN, RMAX = 0.13, 0.30


@dataclass
class Scene:
    seed: int
    home: np.ndarray
    boxes: list
    slots: list
    bin_center: np.ndarray


def bin_slots(center,count):
    return [np.asarray(center)+[x,y] for y in (.074,.037,0,-.037,-.074)
            for x in (-.036,.036)][:count]


def generate(kin, seed, rng, count, fixed_bin):
    angle = rng.uniform(-math.pi, math.pi)
    center = (np.array([0., .24]) if fixed_bin else
              rng.uniform(.195, .227) * np.array([math.cos(angle), math.sin(angle)]))
    slots = bin_slots(center,count)
    boxes = []
    for _ in range(4000):
        angle = rng.uniform(-math.pi, math.pi)
        radius = np.sqrt(rng.uniform(RMIN**2, RMAX**2))
        xy = radius * np.array([math.cos(angle), math.sin(angle)])
        if np.max(abs(xy-center)) < .145 or any(np.linalg.norm(xy-other)<.068 for other,_ in boxes):
            continue
        boxes.append((xy, rng.uniform(-math.pi, math.pi)))
        if len(boxes) == count:
            break
    if len(boxes) != count:
        raise RuntimeError("workspace packing failed")
    home = kin.solve(np.r_[HOME_XY,.16],core.tool_down(0),np.zeros(6))
    return Scene(seed,home,boxes,slots,center)


class ContextPolicy(core.QAgent):
    def __init__(self, values=None, action=None):
        super().__init__()
        self.values = values or {}
        self.action = action
        self.samples = []
        self.context = 0

    def choose(self, phase):
        self.key = f"{phase}/{self.context}"
        i = self.action if self.action is not None else self.values.get(self.key, 0)
        return i,*ACTIONS[i]

    def feedback(self, phase, energy):
        if self.action is not None:
            self.samples.append((self.key,energy))


class Workcell(core.World):
    shared_payload_compensation = True
    nominal_speed = 1.50
    minimum_move_time = 0.68
    final_settle_time = 0.86

    def __init__(self, kin, scene, low, gui=False, reference=None):
        self.low = low
        self.gui = gui
        self.reference = reference
        self.status = ""
        self.drop_count = 0
        self.hud = -1
        self.det = []
        self.curve = []
        self.monitor = None
        self.audit = []
        self.rng = np.random.default_rng(scene.seed + 4551)
        super().__init__(kin,scene,realtime=gui)

    def step(self,*args):
        super().step(*args)
        if self.monitor is not None:
            forces = [0., 0.]
            for contact in p.getContactPoints(self.arm,self.monitor):
                if contact[3] in core.FING:
                    forces[contact[3]-7] += contact[9]
            self.grip_samples += 1
            self.bilateral += int(min(forces)>0)
            self.no_contact += int(max(forces)==0)
            self.gap = self.gap+1 if max(forces)==0 else 0
            if self.gap >= 12:
                raise RuntimeError("Grasp lost during transport. Stopping before the next move.")
        if self.steps % 24 == 0:
            self.curve.append([self.steps,self.energy])
            if self.gui and self.status:
                e = np.interp(self.steps,*np.array(self.reference).T)
                msg = f"{self.status} | {self.energy:.2f} J / baseline {e:.2f} J | {100*(1-self.energy/max(e,1e-8)):.1f}% | drops {self.drop_count}"
                self.hud=p.addUserDebugText(msg,[-.32,0,.38],textSize=1,textColorRGB=[.1,.1,.1],replaceItemUniqueId=self.hud)

    def observe(self, ids):
        # Synthetic noisy pose sensor. Only this adapter and the scorer access object truth.
        out = {}
        for obj in ids:
            xyz, quat = p.getBasePositionAndOrientation(obj)
            yaw = p.getEulerFromQuaternion(quat)[2]
            pos = np.asarray(xyz) + self.rng.normal(0,.00025,3)
            angle = yaw + self.rng.normal(0,math.radians(.5))
            err = (angle-yaw+math.pi/4)%(math.pi/2)-math.pi/4
            out[obj] = pos,angle
            self.det.append(dict(body=obj,xyz=pos.tolist(),yaw=angle,mm=1000*np.linalg.norm(pos-xyz),deg=abs(math.degrees(err))))
        return out

    def solve_at(self, xy, z, yaw, previous):
        radial = self.scenario.home.copy()
        radial[0] -= math.atan2(xy[1],xy[0])
        q = self.kin.solve(np.r_[xy,z],core.tool_down(yaw),radial,retries=1)
        return previous + (q-previous+math.pi)%(2*math.pi)-math.pi

    def clear(self,q,box,grasp=False,loaded=False):
        for j,v in zip(core.ARM_J,q):
            p.resetJointState(self.arm,j,v)
        for j,v in zip(core.FING,core.GRIP_CLOSE if loaded else core.GRIP_OPEN):
            p.resetJointState(self.arm,j,v)
        for obj in [self.plane,*self.bin,*self.boxes]:
            for hit in p.getClosestPoints(self.arm,obj,0.0004):
                link=hit[3]
                if obj==self.plane and link<=0:
                    continue
                if obj==box and (grasp or loaded) and link in core.FING:
                    continue
                if hit[8]<0.0004:
                    return False
        for hit in p.getClosestPoints(self.arm,self.arm,0):
            i,j=sorted((hit[3],hit[4]))
            if i>=0 and j-i>1 and (i,j) not in [(6,8),(7,8)] and hit[8]<-.001:
                return False
        return True

    def plan(self, box, pos, yaw, slot, previous, endpoints=False):
        if self.gui:
            p.configureDebugVisualizer(p.COV_ENABLE_RENDERING,0)
        save=p.saveState()
        try:
            radial=math.atan2(pos[1],pos[0])
            angle=yaw+math.pi/2
            angle=radial+(angle-radial+math.pi/4)%(math.pi/2)-math.pi/4
            bin_yaw=round(math.atan2(slot[1],slot[0])/math.pi)*math.pi
            for extra in (0,math.pi/2,-math.pi/2,math.pi):
                try:
                    az=angle+extra
                    approach=self.solve_at(pos[:2],.051 if self.low else .10,az,previous)
                    down=self.solve_at(pos[:2],pos[2],az,approach)
                    lift=self.solve_at(pos[:2],.075 if self.low else .14,az,down)
                    carry=self.solve_at(slot,.105 if self.low else .14,bin_yaw,lift)
                except RuntimeError:
                    continue
                path=[approach,down,lift,carry]
                # All CAD joints are continuous. Keep wrist references in one
                # software winding window and unwind above obstacles if needed.
                wrist_shift=round((self.scenario.home[-1]-approach[-1])/(2*math.pi))*2*math.pi
                for q in path:
                    q[-1]+=wrist_shift
                if any(abs(q[-1]-self.scenario.home[-1])>2*math.pi for q in path):
                    continue
                start=previous
                routes={}
                for i,goal in enumerate(path):
                    def valid(nodes):
                        source=start
                        for node in nodes:
                            samples=1 if endpoints else max(2,math.ceil(max(abs(node-source))/.15))
                            for t in np.linspace(0,1,samples+1)[1:]:
                                q=source+(node-source)*t
                                if not self.clear(q,box,i in (1,2),i>=2):
                                    return False
                                if i==3:
                                    tcp=self.kin.pose(q)[0]
                                    # Conservative swept payload bound for walls and neighboring cubes.
                                    obstacles=[*self.bin,*(b for b in self.boxes if b!=box)]
                                    if any(np.linalg.norm(tcp-np.clip(tcp,*p.getAABB(ob))) < .027
                                           for ob in obstacles):
                                        return False
                            source=node
                        return True
                    nodes=[goal]
                    if not valid(nodes):
                        if i not in (0,3) or endpoints:
                            break
                        # Fold to a high radial transit pose, slew about the
                        # base at clearance, then unfold above the destination.
                        high=self.scenario.home.copy()
                        high[0],high[-1]=start[0],start[-1]
                        far=high.copy()
                        far[0],far[-1]=goal[0],goal[-1]
                        nodes=[high,far,goal]
                        if not valid(nodes):
                            break
                        for shortcut in ([high,goal],[far,goal]):
                            if valid(shortcut):
                                nodes=shortcut
                                break
                    routes[("approach","descend","lift","carry")[i]]=nodes[:-1]
                    start=goal
                else:
                    self.routes=routes
                    return path
            raise RuntimeError("no clear grasp/transfer path")
        finally:
            p.restoreState(save)
            p.removeState(save)
            if self.gui:
                p.configureDebugVisualizer(p.COV_ENABLE_RENDERING,1)

    def targets(self):
        todo=list(self.boxes)
        # The stationary bin is a calibrated fixture. Resolve its floor frame
        # at runtime; scenario slot coordinates are used only by spawn validation.
        floor_position,_=p.getBasePositionAndOrientation(self.bin[0])
        for slot in bin_slots(floor_position[:2],len(todo)):
            poses=self.observe(todo)
            previous=self.state()[0][:6]
            # Pair similar radial reaches to reduce shoulder and elbow travel.
            radius = np.linalg.norm(slot)
            def transfer_cost(body):
                xy=poses[body][0][:2]
                radial_error=abs(np.linalg.norm(xy)-radius)
                return radial_error + .13*np.linalg.norm(xy-slot)
            for box in sorted(todo,key=transfer_cost):
                pos,yaw=poses[box]
                try:
                    path=self.plan(box,pos,yaw,slot,previous)
                except RuntimeError:
                    continue
                todo.remove(box)
                self.status=f"cube {box} ({pos[0]:+.3f},{pos[1]:+.3f},{pos[2]:.3f}) yaw {math.degrees(yaw):.1f}"
                yield box,path
                break
            else:
                print("no feasible route to slot",slot,"remaining",len(todo),flush=True)
                return

    def set_gripper(self,angles):
        # Limit normal force so the tapered jaws do not squeeze a cube up
        # into the palm during a long transfer.
        p.setJointMotorControlArray(self.arm,core.FING,p.POSITION_CONTROL,
                                    targetPositions=angles,positionGains=[.12,.12],
                                    forces=[.32,.32])

    def grasp(self,box,goal):
        self.status="Closing claws"
        start=self.state()[0][-2:]
        for t in np.linspace(0,1,32):
            self.set_gripper(start+(np.asarray(core.GRIP_CLOSE)-start)*t)
            self.hold(goal,core.DT)
            if self.fingers(box)==list(core.FING):
                break
        self.set_gripper(core.GRIP_CLOSE)
        stable=0
        for _ in range(65):
            self.hold(goal,core.DT)
            stable=stable+1 if self.fingers(box)==list(core.FING) else 0
            if stable>=16:
                break
        if stable<16:
            raise RuntimeError("Both fingers must hold the cube for 16 consecutive steps before lift")
        self.grip_samples=self.bilateral=self.no_contact=self.gap=0
        self.monitor=box
        self.status="Holding cube with both claws"
        return list(core.FING)

    def release(self,box,goal):
        # Two columns leave a channel for the fingers along the bin X axis.
        self.status="Lowering cube into bin"
        tcp,rotation=self.kin.pose(goal)
        target=self.kin.solve(np.r_[tcp[:2],.025],rotation,goal)
        self.vertical_move(goal,target,.57)
        self.hold(target,.09)
        # Ease down until the bin floor bears the payload, allowing for small
        # differences between the calibrated TCP and the cube center.
        for _ in range(14):
            if any(c[9]>0 for c in p.getContactPoints(box,self.bin[0])):
                break
            tip,_=self.kin.pose(target)
            tip[2]-=.00045
            target=self.kin.solve(tip,rotation,target)
            self.hold(target,.045)
        supported=any(c[9]>0 for c in p.getContactPoints(box,self.bin[0]))
        z=p.getBasePositionAndOrientation(box)[0][2]
        if not supported:
            print("Support check",box,z,self.kin.pose(self.state()[0][:6])[0],self.state()[0][-2:],flush=True)
            raise RuntimeError("Bin floor support unconfirmed. Stopped with the claws closed.")
        self.audit.append(dict(body=box,floor_contact=supported,release_height_m=z,
                               gap_above_bin_floor_mm=(z-core.BOX_HALF-core.BIN_FLOOR_T)*1000,
                               bilateral_steps=self.bilateral,total_steps=self.grip_samples,
                               no_contact_steps=self.no_contact))
        self.monitor=None
        self.payload_mass=0.
        self.status="Opening claws"
        self.set_gripper(core.GRIP_OPEN)
        self.hold(target,.16)
        # Withdraw only enough to clear the 70 mm rim, then plan the next
        # pick directly from here instead of returning to the carry waypoint.
        exit_pose=self.kin.solve(np.r_[tcp[:2],.090],rotation,target)
        self.vertical_move(target,exit_pose,.46)
        self.hold(exit_pose,.06)

    def vertical_move(self,start,goal,duration):
        # Interpolate IK knots along the vertical line. Finite differences
        # supply the inverse dynamics feedforward at the simulation timestep.
        xyz,rot=self.kin.pose(start)
        end,_=self.kin.pose(goal)
        knots=[start]
        for ratio in np.linspace(0,1,13)[1:-1]:
            knots.append(self.kin.solve(xyz+(end-xyz)*ratio,rot,knots[-1]))
        knots.append(goal)
        n=round(duration/core.DT)
        t=np.linspace(0,1,n+1)
        progress=t*t*(3-2*t)
        q=np.column_stack([np.interp(progress,np.linspace(0,1,len(knots)),col)
                           for col in np.array(knots).T])
        vel=np.gradient(q,core.DT,axis=0)
        acc=np.gradient(vel,core.DT,axis=0)
        for tick in range(1,n+1):
            self.step(q[tick],vel[tick],acc[tick])

    def move(self,goal,phase,policy,result):
        self.drop_count=result.drops
        # A faster linear velocity step can spike torque on the CAD arm.
        # Keep the linear timing and speed up the smooth learned profiles.
        self.nominal_speed = 1.30 if isinstance(policy,ContextPolicy) else 1.20
        self.minimum_move_time = .68 if isinstance(policy,ContextPolicy) else .80
        for target in [*getattr(self,"routes",{}).get(phase,[]),goal]:
            if isinstance(policy,ContextPolicy):
                policy.context=int(np.linalg.norm(target-self.state()[0][:6])>1.4)
            super().move(target,phase,policy,result)


def execute(seed,count,low,policy,fixed=False,gui=False,reference=None):
    kin=core.ArmKinematics(ROOT/"assembly_1.urdf")
    rng=np.random.default_rng(seed)
    client=p.connect(p.GUI if gui else p.DIRECT)
    try:
        if gui:
            p.configureDebugVisualizer(p.COV_ENABLE_RENDERING,0)
        for attempt in range(80):
            p.resetSimulation()
            scene=generate(kin,seed,rng,count,fixed)
            world=Workcell(kin,scene,low,False)
            try:
                # Require the same feasible spawn for every experimental condition.
                for box,(xy,yaw),slot in zip(world.boxes,scene.boxes,scene.slots):
                    for height in (False,True):
                        world.low=height
                        world.plan(box,np.r_[xy,.015],yaw,slot,scene.home,endpoints=True)
                break
            except RuntimeError:
                continue
        else:
            raise RuntimeError("no feasible scene within generation budget")
        world.low=low
        world.gui=world.realtime=gui
        world.reference=reference
        world.curve=[]
        if gui:
            p.resetDebugVisualizerCamera(.83,35,-48,[0,0,.09])
            p.configureDebugVisualizer(p.COV_ENABLE_RENDERING,1)
        result=world.run(policy)
        world.curve.append([world.steps,result.energy_J])
        row=asdict(result)
        row.update(grip_audit=world.audit,seed=seed,spawn_attempt=attempt+1,bin=scene.bin_center.tolist(),
                   spawn=[[*xy,yaw] for xy,yaw in scene.boxes],detections=world.det,curve=world.curve)
        if gui:
            import time
            saved=reference[-1][1]-result.energy_J
            message=(f"Motion stopped | {result.boxes_placed}/{count} placed | "
                     f"Saved {saved:+.2f} J ({100*saved/reference[-1][1]:+.1f}%) | "
                     f"Final error {result.final_error_mm:.4f} mm | Press Q or close the window")
            print(message,flush=True)
            p.addUserDebugText(message,[-.35,0,.36],textSize=1.15,
                               textColorRGB=[.08,.18,.10],replaceItemUniqueId=world.hud)
            while p.isConnected(client):
                if p.getKeyboardEvents().get(ord("q"),0) & p.KEY_WAS_TRIGGERED:
                    break
                time.sleep(.05)
        return row
    finally:
        if p.isConnected(client):
            p.disconnect(client)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demo",action="store_true")
    ap.add_argument("--fixed-bin",action="store_true")
    ap.add_argument("--seed",type=int,default=8011)
    ap.add_argument("--count",type=int,default=10)
    ap.add_argument("--train",action="store_true")
    ap.add_argument("--variant",choices=["linear","height","policy","both"],default="both")
    ap.add_argument("--out",type=Path)
    args=ap.parse_args()
    if not 1 <= args.count <= 10 or args.seed < 0:
        ap.error("count must be between 1 and 10 and seed must be nonnegative")
    policy_file=ROOT/"random_policy.json"
    if args.train:
        costs={}
        for seed in TRAIN:
            for action in range(len(ACTIONS)):
                agent=ContextPolicy(action=action)
                r=execute(seed,2,True,agent)
                for key,cost in agent.samples:
                    costs.setdefault(key,[[] for _ in ACTIONS])[action].append(cost+10*(2-r["boxes_placed"]))
        values={key:int(np.argmin([np.mean(x) if x else np.inf for x in groups])) for key,groups in costs.items()}
        policy_file.write_text(json.dumps(dict(training_seeds=TRAIN,values=values,costs=costs),indent=2))
        return
    learned=args.demo or args.variant in ("both","policy")
    agent=ContextPolicy(json.loads(policy_file.read_text())["values"]) if learned else core.BaselinePolicy()
    ref=execute(args.seed,args.count,True,core.BaselinePolicy(),args.fixed_bin)["curve"] if args.demo else None
    r=execute(args.seed,args.count,args.demo or args.variant in ("both","height"),agent,args.fixed_bin,args.demo,ref)
    if args.out:
        args.out.write_text(json.dumps(r,indent=2))
    print(f"Simulation ended. {r['boxes_placed']}/{args.count} boxes placed, {r['drops']} drops. "
          f"Energy {r['energy_J']:.3f} J, cycle {r['duration_s']:.2f} s. "
          f"Final pose error {r['final_error_mm']:.5f} mm / {r['final_error_deg']:.5f} deg.",flush=True)


if __name__=="__main__":
    main()

