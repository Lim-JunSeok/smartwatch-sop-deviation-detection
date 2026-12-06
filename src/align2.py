import glob,os,numpy as np,pandas as pd
from common import COLS
def load2(d):
    try:
        a=pd.read_csv(f"{d}/Annotation.csv");w=pd.read_csv(f"{d}/WristMotion.csv")
    except Exception: return None
    if len(w)==0 or len(a)<4: return None
    p=a["time"].values/1e9; p=p-p[0]; t=w["seconds_elapsed"].values
    g=np.linalg.norm(w[COLS[:3]].values,axis=1); k=max(1,int(0.5/np.median(np.diff(t))))
    s=np.convolve(g,np.ones(k)/k,"same")
    def m(a,b):
        i=(t>=a)&(t<b); return s[i].mean() if i.any() else 0
    best=None
    for o in np.arange(max(t[0],0)-3,t[-1]-p[-1]+3,0.05):
        # 프리셋 직후 1~3초는 움직임, 프리셋 직전 1초는 정지
        sc=sum(m(o+x+0.3,o+x+2.5) for x in p[:-1])-sum(m(o+x-1.0,o+x) for x in p)
        if best is None or sc>best[0]: best=(sc,o)
    o=best[1]
    return dict(name=os.path.basename(d),t=t,X=w[COLS].values,press=p+o,s=s)
if __name__=="__main__":
    for n in ["S01_s001","S01_s010","S02_s001","S02_s005","S01_skip_01"]:
        r=load2(f"data/raw/{n}");t=r["t"];P=r["press"]
        L="".join("#" if r["s"][np.searchsorted(t,x)]>=0.25 else "." for x in np.arange(0,t[-1],0.5))
        M=[" "]*len(L)
        for k,p in enumerate(P):
            i=int(p/0.5)
            if 0<=i<len(M):M[i]=str(k)
        print(n,"n_press",len(P));print(" E",L);print(" P","".join(M))
