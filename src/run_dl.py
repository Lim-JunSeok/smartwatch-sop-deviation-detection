import sys
from aug import *
from dl import CNN,raw_windows
from sklearn.metrics import f1_score
mode=sys.argv[1]   # et / etaug / cnn / cnnaug
import re
A=int(re.search(r"aug(\d*)",mode).group(1) or 3) if "aug" in mode else 0
ARCH="lstm" if mode.startswith("lstm") else "cnn"
ss=sessions()
if mode.startswith(("cnn","lstm")):
    for s in ss:s["F"],s["C"],s["E"]=raw_windows(s);s["y"]=labels(s,s["C"],s["E"])
    one=lambda n:raw_windows(n)
else:
    prep(ss,level=1,ctx=1.0);one=lambda n:build(n,1.5,0.25,1,1.0)
if A:add_aug(ss,A,one)
def fit(train):
    tr=expand(train) if A else train
    X=np.vstack([s["F"] for s in tr]);y=np.concatenate([s["y"] for s in tr]);k=y>=0
    m=CNN(arch=ARCH) if mode.startswith(("cnn","lstm")) else ExtraTreesClassifier(400,min_samples_leaf=2,class_weight="balanced",random_state=0,n_jobs=-1)
    return m.fit(X[k],y[k])
t0=time.time()
N={p:[s for s in ss if s["subj"]==p and s["kind"]=="normal"] for p in P};r=[]
for te in P:
    m=fit([s for p in P if p!=te for s in N[p]]);X=np.vstack([s["F"] for s in N[te]]);y=np.concatenate([s["y"] for s in N[te]]);k=y>=0
    r.append(f1_score(y[k],m.predict(X[k]),average="macro"))
dev=evaluate(ss,fit,["S01"]);conf=evaluate(ss,fit,["S02","S03"]);al=evaluate(ss,fit,P) if mode in("et","etaug") else None
print(f"{mode:8s} 창F1 {np.mean(r):.2f} | DEV(준석) {line(dev)} | 확인(시현·동규) {line(conf)} cost_dev={cost(dev):.2f} [{time.time()-t0:.0f}s]",flush=True)
