"""중첩 평가: 시험 사람 X는 설정 선택에 전혀 쓰지 않는다.
바깥: X를 시험 / 안쪽: 나머지 두 명(A,B)끼리 교차(A->B, B->A)로 후보 설정을 비교해 최선을 고름 -> 그 설정으로 X 평가"""
import sys
from aug import *
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
ss=sessions()
prep(ss,level=0,ctx=0)
for s in ss:s["F_base"]=s["F"]
prep(ss,level=1,ctx=1.0)
for s in ss:s["F_full"]=s["F"]
add_aug(ss,3,lambda n:build(n,1.5,0.25,1,1.0))
N={p:[s for s in ss if s["subj"]==p and s["kind"]=="normal"] for p in P}
D={p:[s for s in ss if s["subj"]==p and s["kind"]=="dist"] for p in P}
V={p:[s for s in ss if s["subj"]==p and s["kind"] in("swap","skip")] for p in P}
ETB=lambda:ExtraTreesClassifier(400,min_samples_leaf=2,class_weight="balanced",random_state=0,n_jobs=-1)
CANDS={ # 이름:(특징, 증강, 모델)
 "ET-기본특징":("base",False,ETB),
 "ET-확장특징+문맥":("full",False,ETB),
 "ET-확장+문맥+증강":("full",True,ETB),
 "HistGB-확장+문맥":("full",False,lambda:HistGradientBoostingClassifier(max_iter=200,learning_rate=0.08,class_weight="balanced",random_state=0)),
 "k-NN-확장+문맥":("full",False,lambda:make_pipeline(StandardScaler(),KNeighborsClassifier(15))),
 "로지스틱-확장+문맥":("full",False,lambda:make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=0.5,class_weight="balanced"))),
}
def run(cfg,persons,test_p,k=3,reps=3):
    fs,aug,mk=CANDS[cfg]
    for s in ss:s["F"]=s["F_"+fs]
    def fit(train):
        tr=expand(train) if aug else train
        X=np.vstack([s["F"] for s in tr]);y=np.concatenate([s["y"] for s in tr]);kk=y>=0
        return mk().fit(X[kk],y[kk])
    r=dict(fn=0,nn=0,fd=0,nd=0,det=0,nv=0,typ=0,ex=0)
    trp=[p for p in persons if p!=test_p]
    base=[s for p in trp for s in N[p]+D[p]]
    for rep in range(reps):
        random.seed(rep);idx=list(range(len(N[test_p])));random.shuffle(idx)
        cal=[N[test_p][i] for i in idx[:k]];t=[N[test_p][i] for i in idx[5:]]
        m=fit(base+cal*3);stt=train_stats(base+cal)
        for s in t:r["fn"]+=decode_v2(m,s,stt)!=SOP;r["nn"]+=1
        for s in D[test_p]:r["fd"]+=decode_v2(m,s,stt)!=SOP;r["nd"]+=1
        for s in V[test_p]:q=decode_v2(m,s,stt);r["det"]+=q!=SOP;r["typ"]+=judge(q)==s["kind"];r["ex"]+=q==s["order"];r["nv"]+=1
    return dict(FAn=r["fn"]/r["nn"],FAd=r["fd"]/r["nd"],det=r["det"]/r["nv"],typ=r["typ"]/r["nv"],ex=r["ex"]/r["nv"])
if __name__=="__main__":
    out=[]
    for X in P:
        inner=[p for p in P if p!=X];score={}
        for cfg in CANDS:
            score[cfg]=np.mean([cost(run(cfg,inner,a)) for a in inner])   # A->B, B->A
        best=min(score,key=score.get)
        print(f"\n[시험 {X}] 나머지 {inner}로 고른 설정 점수(낮을수록 좋음):",{k:round(v,2) for k,v in score.items()},flush=True)
        res=run(best,P,X,reps=5);out.append(res)
        print(f"  → 선택: {best} → {X} 결과: {line(res)} | 순서정확 {res['ex']:.2f}",flush=True)
    m=lambda k:np.mean([o[k] for o in out])
    print(f"\n[중첩 평가 평균] 정상FA {m('FAn'):.2f} 방해FA {m('FAd'):.2f} 탐지 {m('det'):.2f} 종류 {m('typ'):.2f} 순서정확 {m('ex'):.2f}")
