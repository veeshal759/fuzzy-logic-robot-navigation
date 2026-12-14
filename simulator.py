"""2D robot simulation with circular obstacles and fuzzy sensor control."""
import numpy as np
from fuzzy_controller import FuzzyRobotController

OBSTACLES=np.array([[5,5.5,1.15],[8,10,1.35],[12,6,1.25],
                    [14.5,13,1.4],[5,15,1.2],[10,16.5,.9]],dtype=float)
RADIUS=.22
def wrap(a): return (a+180)%360-180

def sense(pos,heading,obstacles,max_range=5):
    best=max_range; bearing=0.0
    for ox,oy,rad in obstacles:
        dx,dy=ox-pos[0],oy-pos[1]
        dist=max(0,float(np.hypot(dx,dy)-rad-RADIUS))
        if dist<best:
            best=dist; bearing=wrap(np.degrees(np.arctan2(dy,dx))-heading)
    return best,bearing

def simulate(seed=42,max_steps=650,movement_scale=.09):
    rng=np.random.default_rng(seed); obstacles=OBSTACLES.copy()
    pos=np.array([1.4,1.4],dtype=float); goal=np.array([18.2,18.0])
    heading=45.0; ctl=FuzzyRobotController()
    path=[pos.copy()]; steering=[]; speeds=[]; clearance=5.0
    status="MAX STEPS REACHED"; message="Step limit reached. Review the rule base and simulation settings."
    for _ in range(max_steps):
        vec=goal-pos; gd=float(np.linalg.norm(vec))
        if gd<=.55:
            status="GOAL REACHED"; message="Robot reached the goal using fuzzy steering and speed commands."; break
        goal_angle=wrap(np.degrees(np.arctan2(vec[1],vec[0]))-heading)
        dist,bear=sense(pos,heading,obstacles); clearance=min(clearance,dist)
        dist=np.clip(dist+rng.normal(0,.035),0,5); bear=wrap(bear+rng.normal(0,1.2))
        turn,speed=ctl.compute(dist,goal_angle,bear)
        steering.append(turn); speeds.append(speed)
        heading=wrap(heading+np.clip(turn,-65,65)*.22)
        candidate=pos+movement_scale*(.25+.75*speed)*np.array([np.cos(np.radians(heading)),np.sin(np.radians(heading))])
        hit=any(np.linalg.norm(candidate-o[:2])<=o[2]+RADIUS for o in obstacles)
        if not hit: pos=np.clip(candidate,.25,19.75)
        else: heading=wrap(heading+35)
        path.append(pos.copy())
    return {"path":np.asarray(path),"goal":goal,"obstacles":obstacles,
            "steering":np.asarray(steering),"speed":np.asarray(speeds),
            "stats":{"status":status,"steps":len(path)-1,"min_clearance":clearance,
                     "goal_distance":float(np.linalg.norm(goal-pos)),"message":message}}
