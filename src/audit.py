"""과적합 점검: 학습-시험 격차, 복잡도, 시드 흔들림, 학습곡선"""
import sys
from aug import *
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
part=sys.argv[1]
ss=sessions();prep(ss,level=1,ctx=1.0)
N={p:[s for s in ss if s["subj"]==p and s["kind"]=="normal"] for p in P}
D={p:[s for s in ss if s["subj"]==p and s["kind"]=="dist"] for p in P}
def XY(L_,key="F"):
    X=np.vstack([s[key] for s in L_]);y=np.concatenate([s["y"] for s in L_]);k=y>=0;return X[k],y[k]
def f1(m,L_,key="F"):
    X,y=XY(L_,key);return f1_score(y,m.predict(X),average="macro")
def folds():
    for te in P:yield te,[s for p in P if p!=te for s in N[p]+D[p]],N[te]+D[te]
if part=="gap":      # 모든 ML 모델의 학습/시험 창 F1
    mods={"ExtraTrees":lambda:ExtraTreesClassifier(400,min_samples_leaf=2,class_weight="balanced",random_state=0,n_jobs=-1),
          "랜덤포레스트":lambda:RandomForestClassifier(300,min_samples_leaf=2,class_weight="balanced",random_state=0,n_jobs=-1),
          "HistGB":lambda:HistGradientBoostingClassifier(max_iter=200,learning_rate=0.08,class_weight="balanced",random_state=0),
          "k-NN":lambda:make_pipeline(StandardScaler(),KNeighborsClassifier(15)),
          "로지스틱":lambda:make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=0.5,class_weight="balanced"))}
    print("모델 | 학습 창F1 | 처음 보는 사람 창F1 | 격차 (3명 LOSO 평균, 보정 없음)")
    for n,mk in mods.items():
        a=[];b=[]
        for te,tr,tst in folds():
            X,y=XY(tr);m=mk().fit(X,y);a.append(f1(m,tr));b.append(f1(m,tst))
        print(f"{n:12s} | {np.mean(a):.2f} | {np.mean(b):.2f} | {np.mean(a)-np.mean(b):+.2f}",flush=True)
if part=="capacity":  # ExtraTrees 규제 세기
    print("ExtraTrees 복잡도(min_samples_leaf, max_depth) | 학습F1 | 시험F1 | 격차")
    for msl,md in [(1,None),(2,None),(5,None),(10,None),(20,None),(2,6),(2,10)]:
        a=[];b=[]
        for te,tr,tst in folds():
            X,y=XY(tr);m=ExtraTreesClassifier(300,min_samples_leaf=msl,max_depth=md,class_weight="balanced",random_state=0,n_jobs=-1).fit(X,y);a.append(f1(m,tr));b.append(f1(m,tst))
        print(f"leaf={msl:<2d} depth={str(md):5s} | {np.mean(a):.2f} | {np.mean(b):.2f} | {np.mean(a)-np.mean(b):+.2f}",flush=True)
if part=="seed":
    print("ExtraTrees 시드 5개 흔들림 (시험 창F1, 사람별)")
    for te,tr,tst in folds():
        X,y=XY(tr);r=[f1(ExtraTreesClassifier(300,min_samples_leaf=2,class_weight="balanced",random_state=sd,n_jobs=-1).fit(X,y),tst) for sd in range(5)]
        print(f" {te}: 평균 {np.mean(r):.3f} 표준편차 {np.std(r):.3f} (최소 {min(r):.2f} 최대 {max(r):.2f})",flush=True)
if part=="curve":    # 학습곡선: 사람 수, 세션 수
    print("학습 사람 수 / 세션 비율에 따른 시험 창F1 (ExtraTrees, 평균)")
    for npers in [1,2]:
        r=[]
        for te in P:
            others=[p for p in P if p!=te]
            for tr_p in ([[o] for o in others] if npers==1 else [others]):
                tr=[s for p in tr_p for s in N[p]+D[p]];X,y=XY(tr)
                m=ExtraTreesClassifier(300,min_samples_leaf=2,class_weight="balanced",random_state=0,n_jobs=-1).fit(X,y);r.append(f1(m,N[te]))
        print(f" 학습 {npers}명: 시험 F1 {np.mean(r):.3f}",flush=True)
    for frac in [0.25,0.5,0.75,1.0]:
        r=[]
        for te,tr,tst in folds():
            rng=np.random.default_rng(0);sel=[s for s in tr if rng.random()<frac] or tr
            X,y=XY(sel);m=ExtraTreesClassifier(300,min_samples_leaf=2,class_weight="balanced",random_state=0,n_jobs=-1).fit(X,y);r.append(f1(m,tst))
        print(f" 학습 세션 {int(frac*100)}%: 시험 F1 {np.mean(r):.3f}",flush=True)
