"""v2 파이프라인: 센서 -> 창 분류 -> 단계 후보(run) 추출 -> 신뢰도/길이 게이트 -> SOP 비교"""
import numpy as np
from eval5 import sessions,pre,THR,fit,SOP
STEP=["컵","붓기","젓기","뚜껑"]
def smooth_proba(P,k=5):
    out=np.zeros_like(P);n=len(P)
    for i in range(n): out[i]=P[max(0,i-k//2):i+k//2+1].mean(0)
    return out
def train_stats(train):
    """학습 라벨에서 단계별 연속 구간 길이(창 수) 통계"""
    L={c:[] for c in range(4)}
    for s in train:
        y=s["y"];i=0
        while i<len(y):
            j=i
            while j<len(y) and y[j]==y[i]:j+=1
            if y[i] in L:L[y[i]].append(j-i)
            i=j
    return {c:(np.percentile(v,10),np.percentile(v,90)) for c,v in L.items() if v}
def runs_of(m,s,gap=2):
    P=smooth_proba(m.predict_proba(s["F"]));cls=list(m.classes_);act=s["E"]>=THR
    lab=np.array([cls[i] for i in P.argmax(1)]);conf=P.max(1)
    runs=[];i=0;n=len(lab)
    while i<n:
        if not act[i]:i+=1;continue
        j=i
        while j<n and act[j] and lab[j]==lab[i]:j+=1
        runs.append([int(lab[i]),i,j,float(conf[i:j].mean())]);i=j
    return runs
def decode_v2(m,s,stats,tau=0.35,lo_f=0.25,hi_f=3,once=True):
    cand=[]
    for c,a,b,cf in runs_of(m,s):
        if c==9:continue
        n=b-a;lo,hi=stats[c]
        if n<lo*lo_f or n>hi*hi_f or cf<tau:continue
        cand.append((c,a,b,cf,n*cf))
    if once:   # 같은 단계가 여러 번 잡히면 가장 확실한 하나만 단계로 인정 (나머지는 기타)
        best={}
        for r in cand:
            if r[0] not in best or r[4]>best[r[0]][4]:best[r[0]]=r
        cand=sorted(best.values(),key=lambda r:r[1])
    seq=[r[0] for r in cand]
    return [x for k,x in enumerate(seq) if k==0 or x!=seq[k-1]]
def judge(seq):
    if seq==SOP:return "normal"
    if len(set(seq))==len(seq) and seq==sorted(seq) and len(seq)<4:return "skip"
    if sorted(seq)==SOP:return "swap"
    return "other"
