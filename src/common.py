import glob, os, numpy as np, pandas as pd
STEPS=["컵","따르기","젓기","뚜껑"]
COLS=["rotationRateX","rotationRateY","rotationRateZ","accelerationX","accelerationY","accelerationZ","gravityX","gravityY","gravityZ"]
def load_session(d):
    try:
        a=pd.read_csv(f"{d}/Annotation.csv"); m=pd.read_csv(f"{d}/Metadata.csv"); w=pd.read_csv(f"{d}/WristMotion.csv")
    except Exception: return None
    if len(w)==0 or len(a) not in (4,5): return None
    rec=int(m["recording epoch time"][0]); p=a["time"].values/1e6/1e3
    p=p-p[0]; t=w["seconds_elapsed"].values
    g=np.linalg.norm(w[["rotationRateX","rotationRateY","rotationRateZ"]].values,axis=1)
    k=int(0.5/np.median(np.diff(t))); s=np.convolve(g,np.ones(k)/k,"same")
    offs=np.arange(max(t[0],0),t[-1]-p[-1],0.05)
    def score(o):
        sc=0
        for i,x in enumerate(p):
            idx=min(np.searchsorted(t,o+x)+80,len(s)-1)
            sc+= s[idx] if i<4 else -s[min(idx-80,len(s)-1)]
        return sc
    o=offs[np.argmax([score(x) for x in offs])]
    return dict(name=os.path.basename(d),t=t,X=w[COLS].values,press=p+o)
def all_sessions():
    out=[]
    for d in sorted(glob.glob("data/raw/S0*_s*")):
        s=load_session(d)
        if s: s["subj"]=s["name"][:3]; out.append(s)
    return out
