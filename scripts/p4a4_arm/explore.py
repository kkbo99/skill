"""Reproduce seed 14 before fixing the base pose. Final IK checks use the fixed base."""
import numpy as np, mujoco as mj
from scripts.p4a3_tool.grasp import R
from scripts.p4a3_arm.adapter import SDK_DEG,SIGN,LIMITS
from .plan import build, target
m=build()
m.body_pos[m.body("base_link").id] = 0
d=mj.MjData(m)
lo,hi=np.sort(np.deg2rad(SDK_DEG)*SIGN[:,None],axis=1).T
lo=np.maximum(lo,LIMITS[:,0])+.02
hi=np.minimum(hi,LIMITS[:,1])-.02
rng=np.random.default_rng(8)
p=m.body('rh_hand_base_link').id
j=np.zeros((6,m.nv))
for i in range(250):
 q=rng.uniform(lo,hi)
 for _ in range(100):
  d.qpos[:7]=q
  mj.mj_kinematics(m,d);mj.mj_comPos(m,d)
  e=np.empty(3);mj.mju_mat2Quat(qq:=np.empty(4),(R@d.xmat[p].reshape(3,3).T).flatten());mj.mju_quat2Vel(e,qq,1.)
  err=np.r_[target(0)[2,3]-d.xpos[p,2],e]
  if np.linalg.norm(err)<1e-7:break
  mj.mj_jacBody(m,d,j[:3],j[3:],p)
  J=j[2:,:7]
  delta=J.T@np.linalg.solve(J@J.T+np.eye(4)*.001,err)
  q=np.clip(q+delta/max(1,np.max(abs(delta))/.25),lo,hi)
 if np.linalg.norm(err)<1e-7:
  mj.mj_forward(m,d)
  if abs(q[-1])<.7 and abs(q[-2])<.65 and abs(q[3])<2.15:
   print(i,np.round(q,6),np.round(d.xpos[p],5),np.round(d.xpos[1:9,2],3))
