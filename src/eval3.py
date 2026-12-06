import numpy as np, copy
from eval2 import *
import eval2

def normalize(ss, calib):
    """사람별 z-score. calib: 그 사람의 정상 세션(개인 보정용)"""
    st={}
    for sub in set(s["subj"] for s in ss):
        c=[s for s in calib if s["subj"]==sub]
        if c:
            Z=np.vstack([s["X"] for s in c]); st[sub]=(Z.mean(0),Z.std(0)+1e-6)
    out=[]
    for s in ss:
        s=dict(s); m,sd=st[s["subj"]]; s["X"]=(s["X"]-m)/sd; out.append(s)
    return out

def run(train,test,title):
    return report(train,test,title)

if __name__=="__main__":
    ss=sessions()
    n1=[s for s in ss if s["subj"]=="S01" and s["kind"]=="normal"]
    n2=[s for s in ss if s["subj"]=="S02"]
    dev=[s for s in ss if s["kind"]!="normal"]
    # 개인 보정: 각 사람의 정상 세션 앞 3개만으로 평균/표준편차 추정
    calib=n1[:3]+n2[:3]
    ss_n=normalize(ss,calib); prep(ss_n)
    n1=[s for s in ss_n if s["subj"]=="S01" and s["kind"]=="normal"]
    n2=[s for s in ss_n if s["subj"]=="S02"]
    dev=[s for s in ss_n if s["kind"]!="normal"]
    print("### 개인 보정(정상 3개) 적용")
    report(n1,n2,"A: 준석 정상 → 시현 정상")
    report(n2,n1+dev,"B: 시현 정상 → 준석 정상+이탈")
    # C: 같은 사람 교차검증 (정상 4-fold + 이탈은 매번 시험에 포함), 시현은 항상 학습에 포함
    import random; random.seed(0); idx=list(range(len(n1))); random.shuffle(idx)
    for f in [idx[i::4] for i in range(4)]:
        tr=[n1[i] for i in range(len(n1)) if i not in f]+n2
        report(tr,[n1[i] for i in f]+dev,"C: 준석 fold")
