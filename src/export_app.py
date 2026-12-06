"""앱용 JSON 내보내기: 모델을 C 세션에 실제로 돌려 창별 예측과 인정된 단계 구간을 저장. 학습=S01~S04(정상+방해), final_test와 같은 설정."""
import glob,json
from aug import *
from sop_pipeline import STEP,runs_of
from align2 import load2
FIX=dict(tau=0.35,lo_f=0.25,hi_f=3)
ss=sessions();prep(ss,level=1,ctx=1.0)
one=lambda n:build(n,1.5,0.25,1,1.0)
add_aug(ss,3,one)
tr=[s for s in ss if s["kind"] in("normal","dist")]
X=np.vstack([s["F"] for s in expand(tr)]);y=np.concatenate([s["y"] for s in expand(tr)])
m=ExtraTreesClassifier(400,min_samples_leaf=2,class_weight="balanced",random_state=0,n_jobs=-1).fit(X[y>=0],y[y>=0])
stt=train_stats(tr)
def accepted(s):
    cand=[]
    for c,a,b,cf in runs_of(m,s):
        if c==9:continue
        n=b-a;lo,hi=stt[c]
        if n<lo*FIX["lo_f"] or n>hi*FIX["hi_f"] or cf<FIX["tau"]:continue
        cand.append((c,a,b,cf,n*cf))
    best={}
    for r in cand:
        if r[0] not in best or r[4]>best[r[0]][4]:best[r[0]]=r
    return sorted(best.values(),key=lambda r:r[1])
from sop_pipeline import smooth_proba
index=[]
for d in sorted(glob.glob("data/raw/C*")):
    s=load2(d)
    if s is None:continue
    s["F"],s["C"],s["E"]=one(s)
    t=s["t"];C=s["C"];hop=0.25
    P=smooth_proba(m.predict_proba(s["F"]));cls=list(m.classes_)
    lab=[int(cls[i]) for i in P.argmax(1)]
    steps=[dict(step=int(c),start=round(float(C[a]-hop/2),2),end=round(float(C[min(b,len(C))-1]+hop/2),2),conf=round(float(cf),2)) for c,a,b,cf,_ in accepted(s)]
    k=max(1,int(round(0.1/np.median(np.diff(t)))))
    rot=np.linalg.norm(s["X"][:,:3],axis=1)[::k];acc=np.linalg.norm(s["X"][:,3:6],axis=1)[::k]
    out=dict(name=s["name"],duration=round(float(t[-1]-t[0]),2),t0=float(t[0]),dt=round(float(np.median(np.diff(t)))*k,3),
        rot=[round(float(v),2) for v in rot],acc=[round(float(v),2) for v in acc],
        win=dict(t=[round(float(c-t[0]),2) for c in C],label=lab,active=[bool(e>=THR) for e in s["E"]],conf=[round(float(v),2) for v in P.max(1)]),
        steps=[dict(step=r["step"],start=round(r["start"]-float(t[0]),2),end=round(r["end"]-float(t[0]),2),conf=r["conf"]) for r in steps],
        presses=[round(float(p-t[0]),2) for p in s["press"]])
    json.dump(out,open(f"app/data/{s['name']}.json","w"),ensure_ascii=False,separators=(",",":"))
    index.append(dict(name=s["name"],duration=out["duration"],read=[r["step"] for r in steps]))
json.dump(index,open("app/data/index.json","w"),ensure_ascii=False)
print(len(index),"개 내보냄")
for i in index:print(i["name"],i["duration"],[STEP[c] for c in i["read"]])
