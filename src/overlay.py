import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *
plt.rcParams["font.family"]="AppleGothic"
S=all_sessions(); fig,ax=plt.subplots(4,1,figsize=(11,10),sharex=False)
for k,st in enumerate(STEPS):
    for s in S:
        a,b=s["press"][k],s["press"][k+1]; m=(s["t"]>=a)&(s["t"]<b)
        g=np.linalg.norm(s["X"][m][:,:3],axis=1); x=(s["t"][m]-a)/(b-a)
        ax[k].plot(x,g,color="tab:blue" if s["subj"]=="S01" else "tab:red",alpha=.25,lw=.8)
    ax[k].set_title(f"{st}: 시간 정규화한 손목 회전 크기 (파랑=준석, 빨강=시현)")
plt.tight_layout(); plt.savefig("overlay.png",dpi=90); print(len(S))
