"""서버용 판독 엔진: 저장된 모델을 불러와, 지금까지 들어온 센서 데이터(t 이하)만으로 단계를 읽는다.
학습 설정은 src/final_test.py와 같다(ExtraTrees 400, 1.5초 창/0.25초 간격, 문맥 1초, decode_v2 규칙)."""
import os,sys,io,zipfile,warnings
import numpy as np,pandas as pd,joblib
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,os.path.join(ROOT,"src"))
warnings.filterwarnings("ignore")
from common import COLS
from exp import build,ExtraTreesClassifier,THR
from sop_pipeline import runs_of,smooth_proba,STEP
MODEL_PATH=os.path.join(ROOT,"server","model.joblib")
FIX=dict(tau=0.35,lo_f=0.25,hi_f=3)
HOP=0.25;WIN=1.5

def train_and_save(path=MODEL_PATH):
    """S01~S04 정상+방해 세션(증강 3배 포함)으로 학습해 저장"""
    os.chdir(ROOT)
    from aug import add_aug,expand,prep,sessions,train_stats
    ss=sessions();prep(ss,level=1,ctx=1.0)
    add_aug(ss,3,lambda n:build(n,WIN,HOP,1,1.0))
    tr=[s for s in ss if s["kind"] in("normal","dist")]
    X=np.vstack([s["F"] for s in expand(tr)]);y=np.concatenate([s["y"] for s in expand(tr)])
    m=ExtraTreesClassifier(400,min_samples_leaf=2,class_weight="balanced",random_state=0,n_jobs=-1).fit(X[y>=0],y[y>=0])
    joblib.dump(dict(model=m,stats=train_stats(tr),n_sessions=len(tr)),path)
    return path

_M=None
def model():
    global _M
    if _M is None:_M=joblib.load(MODEL_PATH)
    return _M

def parse_zip(data):
    """Sensor Logger zip → (t[초, 0부터], X[N,9], 눌린 시각)"""
    z=zipfile.ZipFile(io.BytesIO(data))
    names={os.path.basename(n):n for n in z.namelist()}
    w=pd.read_csv(z.open(names["WristMotion.csv"]))
    t=w["seconds_elapsed"].values.astype(float);X=w[COLS].values.astype(float)
    press=[]
    if "Annotation.csv" in names:
        try:
            a=pd.read_csv(z.open(names["Annotation.csv"]))
            press=list(a["time"].values/1e9)
        except pd.errors.EmptyDataError:   # 버튼을 누르지 않은 세션은 빈 파일
            press=[]
    return t-t[0],X,press

def _accepted(m,stt,s):
    cand=[]
    for c,a,b,cf in runs_of(m,s):
        if c==9:continue
        n=b-a;lo,hi=stt[c]
        if n<lo*FIX["lo_f"] or n>hi*FIX["hi_f"] or cf<FIX["tau"]:continue
        cand.append((c,a,b,cf,n*cf))
    best={}
    for r in cand:   # 같은 단계가 여러 번 잡히면 가장 확실한 하나만
        if r[0] not in best or r[4]>best[r[0]][4]:best[r[0]]=r
    return sorted(best.values(),key=lambda r:r[1])

def analyze(t,X,upto):
    """t<=upto 인 센서 데이터만 사용해 판독. 반환: 창별 예측, 인정된 단계 구간"""
    k=int(np.searchsorted(t,upto,side="right"))
    if k<int(WIN/np.median(np.diff(t)))+2:return dict(win=dict(t=[],label=[],active=[],conf=[]),steps=[],seq=[],used=float(upto))
    s=dict(t=t[:k],X=X[:k])
    s["F"],s["C"],s["E"]=build(s,WIN,HOP,1,1.0)
    M=model();m=M["model"]
    P=smooth_proba(m.predict_proba(s["F"]));cls=list(m.classes_)
    lab=[int(cls[i]) for i in P.argmax(1)]
    steps=[dict(step=int(c),start=round(float(s["C"][a]-HOP/2),2),end=round(float(s["C"][min(b,len(s["C"]))-1]+HOP/2),2),conf=round(float(cf),2))
           for c,a,b,cf,_ in _accepted(m,M["stats"],s)]
    return dict(win=dict(t=[round(float(c),2) for c in s["C"]],label=lab,active=[bool(e>=THR) for e in s["E"]],conf=[round(float(v),2) for v in P.max(1)]),
        steps=steps,seq=[x["step"] for x in steps],used=float(upto))
