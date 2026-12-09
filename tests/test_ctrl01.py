import numpy as np
import pytest
from dataclasses import replace

pytest.importorskip("mujoco")
from dexdemo.simulation.contact_execution import ContactExecution, Observation, WINDOW


def two_digits():
    return Observation(np.array([.5,.5,0.,0.,0.]),np.array([[.5,0,0],[-.5,0,0],[0,0,0],[0,0,0],[0,0,0]]),
                       np.zeros(5),np.zeros(3),np.array([1.,0,0,0]),np.zeros(6),np.zeros(6),.49,0.,False,np.full(5,.8))


def test_only_continuous_load_triggers_lift():
    policy=ContactExecution("C")
    obs=two_digits()
    for step in range(1400,1400+WINDOW-1):
        policy.observe(step,obs)
    assert policy.lift is None
    policy.observe(1400+WINDOW-1,replace(obs,loads=np.ones(5)*.001))
    assert policy.streak==0
    for step in range(1500,1500+WINDOW):
        policy.observe(step,obs)
    assert policy.lift==1500+WINDOW-1


@pytest.mark.parametrize("kind",["single","brief","wrong_direction","open"])
def test_timeout_never_lifts(kind):
    policy=ContactExecution("C")
    obs=two_digits()
    for step in range(1400,1901):
        reading=obs
        if kind=="single":
            reading=replace(obs,loads=np.array([1.,0,0,0,0]))
        elif kind=="wrong_direction":
            reading=replace(obs,normals=np.tile([0.,0.,-1.],(5,1)))
        elif kind=="open" or step%20==0:
            reading=replace(obs,loads=np.zeros(5))
        policy.observe(step,reading)
    assert policy.abort=="ContactTimeout" and policy.lift is None


@pytest.mark.parametrize("reading,reason",[(None,"InvalidObservation"),
                        (replace(two_digits(),forbidden=True),"ForbiddenCollision"),
                        (replace(two_digits(),coupling=.021),"DriveOrCouplingLimit")])
def test_fault_aborts(reading,reason):
    policy=ContactExecution("D")
    policy.observe(1400,reading)
    assert policy.abort==reason and policy.lift is None


def test_adjustment_with_uncertified_sweep_aborts(monkeypatch):
    from types import SimpleNamespace
    from dexdemo.simulation import contact_execution as mod
    monkeypatch.setattr(mod.mj,"MjData",lambda m: SimpleNamespace(qpos=np.zeros(6)))
    monkeypatch.setattr(mod,"fixed_closure_clear",lambda *args,**kwargs: False)
    hand=SimpleNamespace(names=tuple("rh_"+d+"_pitch" for d in ("thumb","thumb","index","middle","ring","pinky")),
                         bounds=np.tile([0.,1.],(6,1)),drivers=np.arange(6))
    rig=SimpleNamespace(hand=hand,model=None,data=SimpleNamespace(qpos=np.zeros(6)),qadr=np.arange(6))
    policy=ContactExecution("D")
    policy.adjust(1450,two_digits(),rig,np.zeros(6),np.ones(6)*.4,.004,None)
    assert policy.abort=="SweepRejected" and np.all(policy.offset==0)


def test_wrong_region_and_palm_do_not_count():
    from types import SimpleNamespace
    from dexdemo.simulation.contact_execution import oracle
    model=SimpleNamespace(body=lambda _: SimpleNamespace(name="rh_hand_base_link"),
                          geom_bodyid=[0,0,0],body_subtreemass=[.05])
    data=SimpleNamespace(contact=[None,None],ctrl=np.zeros(6),actuator_length=np.zeros(6),actuator_force=np.zeros(6))
    rig=SimpleNamespace(hand_geoms={0},allowed={1},model=model,data=data,drives=np.arange(6),tool=0)
    records=[(0,0,target,0,0,0,0,0,1,1,0,0,0,0,0,0) for target in (1,2)]
    result=oracle(rig,records,np.zeros(3),np.array([1,0,0,0]),0.,True)
    assert result.loads.sum()==0 and result.forbidden


def test_progressive_requires_wrench_margin(monkeypatch):
    from dexdemo.simulation import contact_execution as mod
    policy=mod.ProgressiveExecution(False)
    monkeypatch.setattr(mod,"support_margin",lambda *args: dict(margin=0.))
    from types import SimpleNamespace
    for k in range(1400,1901):
        policy.observe_rig(k,two_digits(),SimpleNamespace(data=None),.49)
    assert policy.abort and policy.micro is None and policy.lift is None


def test_progressive_separation_and_independent_hold(monkeypatch):
    from types import SimpleNamespace
    from dexdemo.simulation import contact_execution as mod
    policy=mod.ProgressiveExecution(False)
    monkeypatch.setattr(mod,"support_margin",lambda *args: dict(margin=.02))
    rig=SimpleNamespace(data=None)
    for k in range(1400,1650):
        policy.observe_rig(k,two_digits(),rig,.49)
    assert policy.micro==1449 and policy.lift is None
    for k in range(1650,1750):
        policy.observe_rig(k,two_digits(),rig,0.)
    assert policy.lift==1749
    policy.observe_rig(1750,None,rig,0.)
    assert policy.abort=="UnsafeProbe"
