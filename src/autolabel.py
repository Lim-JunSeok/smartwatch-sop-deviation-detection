"""버튼 없는 라벨링: 정상 순서(컵→붓기→젓기→뚜껑)를 아는 세션의 활성 창을 상태열에 세미마르코프 동적계획법으로 배정한다.
점수 = 모델 로그확률 합 + 단계별 지속시간 사전(학습 라벨의 로그정규). 상태: e0,컵,e1,붓기,e2,젓기,e3,뚜껑,e4 (e=기타, 건너뛸 수 있음)."""
import numpy as np
STC=[9,0,9,1,9,2,9,3,9]
def dur_prior(train):
    L={k:[] for k in range(4)}
    for s in train:
        if s.get("kind")!="normal" and s.get("kind")!="dist":continue
        for k in range(4):
            n=int((s["y"]==k).sum())
            if n>0:L[k].append(n)
    return {k:(float(np.mean(np.log(v))),float(np.std(np.log(v)))+0.15) for k,v in L.items()}
def align(F_prob,E,thr,prior,lam=1.0,alpha=0.0,dmax=90):
    """F_prob: 창별 5클래스 확률(클래스 순서 0,1,2,3,9). 반환: 창별 라벨(-1=정지)"""
    cls=[0,1,2,3,9];idx=[i for i in range(len(E)) if E[i]>=thr];n=len(idx)
    lp=np.log(F_prob[idx]+1e-6)
    if alpha>0:lp=lp-alpha*np.log(F_prob[idx].mean(0)+1e-6)   # 세션 평균 확률로 한쪽 쏠림 보정
    cs=np.vstack([np.zeros(5),np.cumsum(lp,0)])
    K=9;NEG=-1e18;dp=np.full((n+1,K),NEG);bp={}
    def seg(i,d,k):return cs[i,cls.index(STC[k])]-cs[i-d,cls.index(STC[k])]
    def pen(k,d):
        if k%2==0:return 0.0
        mu,sd=prior[(k-1)//2];return -lam*((np.log(d)-mu)**2)/(2*sd*sd)
    prevs=lambda k:[j for j in ([k-1] if k>=1 else [])+([k-2] if k>=2 and k%2==1 else [])]
    for i in range(1,n+1):
        for k in range(K):
            for d in range(1,min(dmax,i)+1):
                base=None
                if i-d==0:
                    if k in (0,1):base=(0.0,-1)
                else:
                    best=max(prevs(k),key=lambda j:dp[i-d,j],default=None)
                    if best is not None and dp[i-d,best]>NEG/2:base=(dp[i-d,best],best)
                if base is None:continue
                v=base[0]+seg(i,d,k)+pen(k,d)
                if v>dp[i,k]:dp[i,k]=v;bp[(i,k)]=(d,base[1])
    k=max((7,8),key=lambda j:dp[n,j]);i=n;lab=np.full(n,9)
    while i>0:
        d,pk=bp[(i,k)];lab[i-d:i]=STC[k];i-=d;k=pk
        if k<0:break
    y=np.full(len(E),-1)
    for ii,l in zip(idx,lab):y[ii]=l
    return y
