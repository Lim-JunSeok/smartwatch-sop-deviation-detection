import glob, numpy as np, pandas as pd, os
def load(d):
    a=pd.read_csv(f"{d}/Annotation.csv"); m=pd.read_csv(f"{d}/Metadata.csv"); w=pd.read_csv(f"{d}/WristMotion.csv")
    rec=int(m["recording epoch time"][0])
    press=(a["time"].values/1e6-rec)/1e3  # uptime-based, relative offset unknown
    press=press-press[0]
    t=w["seconds_elapsed"].values
    g=np.linalg.norm(w[["rotationRateX","rotationRateY","rotationRateZ"]].values,axis=1)
    return a,press,t,g
def smooth(g,t,win=0.5):
    dt=np.median(np.diff(t)); k=int(win/dt); return np.convolve(g,np.ones(k)/k,"same")
for d in sorted(glob.glob("data/raw/S0*_s*")):
    try: a,p,t,g=load(d)
    except Exception as e: print(os.path.basename(d),"워치 데이터 없음/오류"); continue
    s=smooth(g,t)
    # motion onset: first time smoothed gyro > 0.4
    m=t>=0; on=t[m][np.argmax(s[m]>0.4)]
    # best offset: press pattern vs motion energy (maximize mean energy shortly after each press... use onset anchor)
    offs=np.arange(0,t[-1]-p[-1],0.05)
    def score(o):
        sc=0
        for i,x in enumerate(p):
            idx=np.searchsorted(t,o+x); 
            sc+= s[min(idx+int(100*0.8),len(s)-1)] if i<4 else -s[min(idx,len(s)-1)]  # motion just after press1-4, still at end
        return sc
    best=offs[np.argmax([score(o) for o in offs])]
    print(os.path.basename(d),"n_press",len(p),"gaps",np.round(np.diff(p),1),"t범위 %.1f~%.1f"%(t[0],t[-1]),"onset %.1f"%on,"first_press@%.1f"%best,"lead %.1f"%(on-best))
