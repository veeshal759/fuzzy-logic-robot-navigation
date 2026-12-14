"""Mamdani fuzzy inference system with centroid defuzzification."""
import numpy as np
import pandas as pd

def trimf(x, abc):
    a,b,c=abc; x=np.asarray(x,dtype=float)
    l=np.divide(x-a,b-a,out=np.zeros_like(x),where=(b-a)!=0)
    r=np.divide(c-x,c-b,out=np.zeros_like(x),where=(c-b)!=0)
    return np.maximum(0,np.minimum(l,r))

def trapmf(x, abcd):
    a,b,c,d=abcd; x=np.asarray(x,dtype=float)
    rise=np.divide(x-a,b-a,out=np.ones_like(x),where=(b-a)!=0)
    fall=np.divide(d-x,d-c,out=np.ones_like(x),where=(d-c)!=0)
    return np.maximum(0,np.minimum(1,np.minimum(rise,fall)))

def mf(value, spec):
    kind,points=spec
    fn=trapmf if kind=="trap" else trimf
    return float(fn(np.array([value]),points)[0])

def centroid(x, y):
    if hasattr(np, "trapezoid"):
        integrate = np.trapezoid
    else:
        integrate = np.trapz

    area = integrate(y, x)

    if area <= 1e-12:
        return 0.0

    return float(integrate(x * y, x) / area)

class FuzzyRobotController:
    def __init__(self):
        self.distance={"near":("trap",(0,0,.8,1.8)),"medium":("tri",(.8,2.5,4)),
                       "far":("trap",(3,4.2,5,5))}
        self.angle={"right":("trap",(-180,-180,-70,0)),"center":("tri",(-45,0,45)),
                    "left":("trap",(0,70,180,180))}
        self.bearing={"right":("trap",(-180,-180,-70,0)),"front":("tri",(-55,0,55)),
                      "left":("trap",(0,70,180,180))}
        self.steering={"hard_right":("trap",(-90,-90,-65,-35)),"right":("tri",(-65,-35,0)),
                       "straight":("tri",(-18,0,18)),"left":("tri",(0,35,65)),
                       "hard_left":("trap",(35,65,90,90))}
        self.speed={"stop":("trap",(0,0,.08,.2)),"slow":("tri",(.08,.28,.5)),
                    "medium":("tri",(.3,.58,.82)),"fast":("trap",(.65,.85,1,1))}
        self.rules=self._make_rules()

    def _make_rules(self):
        rules=[]
        centers={"right":-90,"center":0,"left":90,"front":0}
        for dist in ("near","medium","far"):
            for goal in ("right","center","left"):
                for bearing in ("right","front","left"):
                    weight={"near":1.0,"medium":.58,"far":.12}[dist]
                    desired=np.clip(centers[goal]-centers[bearing]*weight,-90,90)
                    steering=("hard_right" if desired<=-48 else "right" if desired<=-14
                              else "straight" if desired<14 else "left" if desired<48 else "hard_left")
                    speed=("stop" if abs(desired)>55 else "slow") if dist=="near" else (
                           ("slow" if abs(desired)>45 else "medium") if dist=="medium" else
                           ("medium" if abs(desired)>55 else "fast"))
                    rules.append((dist,goal,bearing,steering,speed))
        return rules

    def rule_table(self):
        return pd.DataFrame(self.rules,columns=["Obstacle distance","Goal angle","Obstacle bearing","Steering action","Speed action"])

    def compute(self, obstacle_distance, goal_angle, obstacle_bearing):
        inputs={"distance":(np.clip(obstacle_distance,0,5),self.distance),
                "goal":(np.clip(goal_angle,-180,180),self.angle),
                "bearing":(np.clip(obstacle_bearing,-180,180),self.bearing)}
        sx=np.linspace(-90,90,721); vx=np.linspace(0,1,401)
        sout=np.zeros_like(sx); vout=np.zeros_like(vx)
        for dist,goal,bear,sterm,vterm in self.rules:
            strength=min(mf(inputs["distance"][0],inputs["distance"][1][dist]),
                         mf(inputs["goal"][0],inputs["goal"][1][goal]),
                         mf(inputs["bearing"][0],inputs["bearing"][1][bear]))
            if strength<=0: continue
            sk,sp=self.steering[sterm]; vk,vp=self.speed[vterm]
            sm=np.minimum(strength,(trapmf if sk=="trap" else trimf)(sx,sp))
            vm=np.minimum(strength,(trapmf if vk=="trap" else trimf)(vx,vp))
            sout=np.maximum(sout,sm); vout=np.maximum(vout,vm)
        return centroid(sx,sout),centroid(vx,vout)
