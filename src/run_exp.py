from exp import *
ss=sessions();res=[]
configs=[("기준(v2)",dict(level=0,ctx=0),"et"),("특징+",dict(level=1,ctx=0),"et"),("문맥1.0s",dict(level=0,ctx=1.0),"et"),("특징+문맥",dict(level=1,ctx=1.0),"et"),
         ("창1.0s",dict(level=0,ctx=0,win=1.0),"et"),("창2.0s",dict(level=0,ctx=0,win=2.0),"et"),("특징+문맥/RF",dict(level=1,ctx=1.0),"rf"),("특징+문맥/HGB",dict(level=1,ctx=1.0),"hgb"),("특징+문맥/ET균형",dict(level=1,ctx=1.0),"etb")]
for name,fc,mn in configs:
    t0=time.time();prep(ss,**fc);fit=mkfit(mn)
    dev=evaluate(ss,fit,["S01"]);conf=evaluate(ss,fit,["S02","S03"])
    res.append((cost(dev),name));print(f"{name:14s} DEV(준석) {line(dev)} | 확인(시현·동규) {line(conf)} [{time.time()-t0:.0f}s]",flush=True)
print("\nDEV 기준 최선:",min(res))
