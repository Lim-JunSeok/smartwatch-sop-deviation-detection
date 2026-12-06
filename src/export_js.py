"""브라우저용 내보내기: 압축 모델(ExtraTrees 100그루, min_samples_leaf 5)과 데모 세션 센서 원본을 JS 파일로 저장.
학습 설정(데이터·증강·특징)은 final_test와 같고 나무 수와 잎 크기만 줄였다. app/model_data.js, app/sessions_data.js,
검증용 기준값 app/test/ref.json 을 만든다."""
import sys,os,glob,json,base64
import numpy as np
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT);sys.path.insert(0,os.path.join(ROOT,"src"));sys.path.insert(0,os.path.join(ROOT,"server"))
import warnings;warnings.filterwarnings("ignore")
import engine
from aug import add_aug,expand,prep,sessions,train_stats
from exp import build,ExtraTreesClassifier
NT,LEAF=100,5
ss=sessions();prep(ss,level=1,ctx=1.0);add_aug(ss,3,lambda n:build(n,1.5,0.25,1,1.0))
tr=[s for s in ss if s["kind"] in("normal","dist")]
X=np.vstack([s["F"] for s in expand(tr)]);y=np.concatenate([s["y"] for s in expand(tr)])
m=ExtraTreesClassifier(NT,min_samples_leaf=LEAF,class_weight="balanced",random_state=0,n_jobs=-1).fit(X[y>=0],y[y>=0])
stt=train_stats(tr)
engine._M=dict(model=m,stats=stt)
import joblib;joblib.dump(engine._M,"server/model_small.joblib")
# --- 모델 패킹
thr=[];lt=[];rt=[];ft=[];pb=[];off=[0]
for e in m.estimators_:
    T=e.tree_;v=T.value[:,0,:];v=v/v.sum(1,keepdims=True)
    thr.append(T.threshold.astype(np.float64));lt.append(T.children_left.astype(np.int32));rt.append(T.children_right.astype(np.int32))
    ft.append(np.where(T.children_left<0,-1,T.feature).astype(np.int16));pb.append(np.round(v*65535).astype(np.uint16));off.append(off[-1]+T.node_count)
parts=[np.concatenate(thr),np.concatenate(lt),np.concatenate(rt),np.concatenate(pb).ravel(),np.concatenate(ft)]
buf=b"".join(p.tobytes() for p in parts)
N=off[-1]
hdr=dict(nodes=N,trees=NT,offsets=off,classes=[int(c) for c in m.classes_],stats={str(k):[float(a),float(b)] for k,(a,b) in stt.items()},
         note=f"ExtraTrees {NT}그루 leaf {LEAF}, 학습 세션 {len(tr)}개(증강 3배 포함)")
open("app/model_data.js","w").write("window.MODEL_HDR="+json.dumps(hdr,ensure_ascii=False)+";\nwindow.MODEL_B64=\""+base64.b64encode(buf).decode()+"\";\n")
print("모델 노드",N,"크기 MB",len(buf)/1e6)
# --- 데모 세션 원본
TITLE={}
for i in range(1,16):TITLE[i]=f"C{i:02d}_normal" if i<=10 else f"C{i:02d}_x"
files=sorted(glob.glob("data/연달아/*.zip"));S=[];ref={}
for i,f in enumerate(files,1):
    t,Xs,_=engine.parse_zip(open(f,"rb").read())
    S.append(dict(name=TITLE[i],n=len(t),t=base64.b64encode(t.astype(np.float64).tobytes()).decode(),X=base64.b64encode(Xs.astype(np.float64).tobytes()).decode()))
    if i in (1,13):
        s=dict(t=t,X=Xs);s["F"],s["C"],s["E"]=build(s,1.5,0.25,1,1.0)
        P=m.predict_proba(s["F"])
        ref[TITLE[i]]=dict(F=s["F"].tolist(),C=s["C"].tolist(),E=s["E"].tolist(),P=P.tolist())
    r=engine.analyze(t,Xs,t[-1]);ref.setdefault("final",{})[TITLE[i]]=dict(seq=r["seq"],steps=r["steps"])
    mid=engine.analyze(t,Xs,15.0);ref.setdefault("mid15",{})[TITLE[i]]=mid["seq"]
open("app/sessions_data.js","w").write("window.SESSIONS="+json.dumps(S)+";\n")
os.makedirs("app/test",exist_ok=True);json.dump(ref,open("app/test/ref.json","w"))
print("세션",len(S),"개 저장")
for k,v in ref["final"].items():print(k,[engine.STEP[c] for c in v["seq"]])
