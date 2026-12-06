"""자동 라벨의 정확도를 버튼 라벨이 있는 세션(S02 정상)으로 검증하고, 친구 정상 세션에 적용해 분포를 본다."""
import sys,os,glob,warnings
warnings.filterwarnings("ignore")
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));os.chdir(ROOT);sys.path.insert(0,"src");sys.path.insert(0,"server")
from aug import *
from autolabel import align,dur_prior
import engine
ss=sessions();prep(ss,level=1,ctx=1.0);add_aug(ss,3,lambda n:build(n,1.5,0.25,1,1.0))
def fit(tr):
    X=np.vstack([s["F"] for s in expand(tr)]);y=np.concatenate([s["y"] for s in expand(tr)])
    return ExtraTreesClassifier(400,min_samples_leaf=2,class_weight="balanced",random_state=0,n_jobs=-1).fit(X[y>=0],y[y>=0])
# 1) 검증: S02 정상을 시험 사람으로(학습은 S01,S03,S04), 자동 라벨 vs 버튼 라벨
tr=[s for s in ss if s["subj"] in("S01","S03","S04") and s["kind"] in("normal","dist")]
m=fit(tr);pr=dur_prior(tr);print("지속시간 사전(로그 평균,표준편차):",{k:(round(a,2),round(b,2)) for k,(a,b) in pr.items()},flush=True)
te=[s for s in ss if s["subj"]=="S02" and s["kind"]=="normal"]
for lam,alpha in [(0,0),(1,0),(1,0.5),(2,0.5)]:
    acc=[];f1s=[]
    for s in te:
        y=align(m.predict_proba(s["F"]),s["E"],THR,pr,lam=lam,alpha=alpha);k=s["y"]>=0
        # 버튼 라벨의 기타(9)는 단계 라벨이 없는 창이라 단계 창(0~3)만 비교
        st=(s["y"]>=0)&(s["y"]<4);acc.append(float((y[st]==s["y"][st]).mean()))
    print(f"자동 라벨 λ={lam} α={alpha}: 단계 창 일치율 평균 {np.mean(acc):.2f} (최소 {np.min(acc):.2f})",flush=True)
