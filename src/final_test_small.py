"""최종 시험(S04): 설정은 결과를 보기 전에 고정. 학습=S01~S03, 보정=S04 정상 3개, 시험=S04 나머지. 한 번만 실행."""
from aug import *
from sop_pipeline import STEP
FIX=dict(tau=0.35,lo_f=0.25,hi_f=3)
ss=sessions();prep(ss,level=1,ctx=1.0)
one=lambda n:build(n,1.5,0.25,1,1.0)
add_aug(ss,3,one)
nm=lambda q:"→".join(STEP[i] for i in q) or "(없음)"
tr0=[s for s in ss if s["subj"] in P and s["kind"] in("normal","dist")]
T=[s for s in ss if s["subj"]=="S04"]
N4=[s for s in T if s["kind"]=="normal"];D4=[s for s in T if s["kind"]=="dist"];V4=[s for s in T if s["kind"] in("swap","skip")]
print("S04 세션: 정상",len(N4),"이탈",len(V4),"방해",len(D4))
fit=mkfit_et=lambda tr:(lambda X,y:ExtraTreesClassifier(100,min_samples_leaf=5,class_weight="balanced",random_state=0,n_jobs=-1).fit(X[y>=0],y[y>=0]))(np.vstack([s["F"] for s in expand(tr)]),np.concatenate([s["y"] for s in expand(tr)]))
for k in [0,3]:
    R=dict(fn=0,nn=0,fd=0,nd=0,det=0,nv=0,typ=0,ex=0);detail={}
    for rep in range(5 if k else 1):
        random.seed(rep);idx=list(range(len(N4)));random.shuffle(idx)
        cal=[N4[i] for i in idx[:k]];test_n=[N4[i] for i in idx[k:]] if k else N4
        if k==3: test_n=[N4[i] for i in idx[3:]]
        m=fit(tr0+cal*3);stt=train_stats(tr0+cal)
        for s in test_n:q=decode_v2(m,s,stt,**FIX);R["fn"]+=q!=SOP;R["nn"]+=1
        for s in D4:q=decode_v2(m,s,stt,**FIX);R["fd"]+=q!=SOP;R["nd"]+=1;detail.setdefault(s["name"],[]).append(nm(q))
        for s in V4:
            q=decode_v2(m,s,stt,**FIX);R["det"]+=q!=SOP;R["typ"]+=judge(q)==s["kind"];R["ex"]+=q==s["order"];R["nv"]+=1;detail.setdefault(s["name"],[]).append(nm(q))
    print(f"\n[보정 {k}개] 정상FA {R['fn']/R['nn']:.2f} ({R['fn']}/{R['nn']}) | 방해FA {R['fd']/R['nd']:.2f} ({R['fd']}/{R['nd']}) | 이탈 탐지 {R['det']/R['nv']:.2f} ({R['det']}/{R['nv']}) | 종류 식별 {R['typ']/R['nv']:.2f} | 순서 정확 {R['ex']/R['nv']:.2f}")
    if k==3:
        for s in V4+D4:
            from collections import Counter
            c=Counter(detail[s["name"]]).most_common(1)[0]
            print(f"  {s['name']:12s} 실제 {nm(s['order']):22s} → 읽음 {c[0]} ({c[1]}/5회)")
