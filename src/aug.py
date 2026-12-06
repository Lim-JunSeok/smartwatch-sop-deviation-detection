import numpy as np
from exp import *
def rot_mat(rng,deg):
    a=rng.normal(size=3);a/=np.linalg.norm(a);th=np.deg2rad(rng.uniform(-deg,deg));K=np.array([[0,-a[2],a[1]],[a[2],0,-a[0]],[-a[1],a[0],0]])
    return np.eye(3)+np.sin(th)*K+(1-np.cos(th))*K@K
def augment(s,rng):
    """시간 늘리기/줄이기, 손목 회전(±20°), 크기 변화, 노이즈. 프리셋 시각도 같이 늘림 → 라벨 규칙 그대로 재적용"""
    a=rng.uniform(0.85,1.15);R=rot_mat(rng,20);X=s["X"].copy()
    for j in (0,3,6):X[:,j:j+3]=X[:,j:j+3]@R.T
    X[:,:6]*=rng.uniform(0.85,1.15)
    X+=rng.normal(size=X.shape)*0.02*X.std(0)
    n=dict(s);n["X"]=X;n["t"]=s["t"]*a;n["press"]=s["press"]*a;return n
def add_aug(ss,A,prep_one,seed=0):
    rng=np.random.default_rng(seed)
    for s in ss:
        s["aug"]=[]
        for _ in range(A):
            n=augment(s,rng);n["F"],n["C"],n["E"]=prep_one(n);n["y"]=labels(n,n["C"],n["E"]);s["aug"].append(dict(F=n["F"],y=n["y"]))
def expand(train):
    out=list(train)
    for s in train:out+=s.get("aug",[])
    return out
