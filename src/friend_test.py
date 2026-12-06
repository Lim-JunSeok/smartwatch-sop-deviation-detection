"""새 사람(친구) 연속 촬영 시험. 학습: (A) 기존 S01~S04, (B) 여기에 S01 연속 촬영 C01~C10 추가. 친구 세션은 학습에 쓰지 않는다.
정답(촬영 메모): 1~4 정상, 5 누락(젓기), 6 누락(컵), 7 순서 바뀜(젓기 먼저), 8 파일 비어 있음."""
import sys,os,glob,warnings
warnings.filterwarnings("ignore")
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));os.chdir(ROOT);sys.path.insert(0,"src");sys.path.insert(0,"server")
from aug import *
from sop_pipeline import STEP
from align2 import load2
import engine
SOPL=[0,1,2,3]
TRUTH={1:SOPL,2:SOPL,3:SOPL,4:SOPL,5:[0,1,3],6:[1,2,3],7:[0,2,1,3]}
ss=sessions();prep(ss,level=1,ctx=1.0)
one=lambda n:build(n,1.5,0.25,1,1.0)
C=[]
for d in sorted(glob.glob("data/raw/C*_normal")):
    s=load2(d)
    if s is None:continue
    s["order"]=SOP;s["subj"]="C";s["kind"]="normal";C.append(s)
prep(C,level=1,ctx=1.0)
allS=ss+C;add_aug(allS,3,one)
def fit(tr):
    X=np.vstack([s["F"] for s in expand(tr)]);y=np.concatenate([s["y"] for s in expand(tr)])
    return ExtraTreesClassifier(400,min_samples_leaf=2,class_weight="balanced",random_state=0,n_jobs=-1).fit(X[y>=0],y[y>=0])
base=[s for s in ss if s["kind"] in("normal","dist")]
files=sorted(glob.glob("data/연달아/2026-10-07_*.zip"))[:7]
data=[engine.parse_zip(open(f,"rb").read()) for f in files]
for name,tr in [("A 기존 학습",base),("B + S01 연속 촬영 10개",base+C)]:
    m=fit(tr);engine._M=dict(model=m,stats=train_stats(tr))
    fa=0;det=0;ex=0;rows=[]
    for i,(t,X,_) in enumerate(data,1):
        q=engine.analyze(t,X,t[-1])["seq"];tr_=TRUTH[i]
        rows.append(f"  {i} 실제 {'→'.join(STEP[c] for c in tr_):14s} 읽음 {'→'.join(STEP[c] for c in q) or '(없음)'}")
        if tr_==SOPL:fa+=q!=SOPL
        else:det+=q!=SOPL
        ex+=q==tr_
    print(f"[{name}] 정상 오경보 {fa}/4 | 이탈 탐지 {det}/3 | 순서 정확 {ex}/7");print("\n".join(rows),flush=True)
