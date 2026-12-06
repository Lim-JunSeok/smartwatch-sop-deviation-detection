import random,numpy as np,time
from scipy.signal import welch,find_peaks
from scipy.stats import skew,kurtosis
from sklearn.ensemble import ExtraTreesClassifier,RandomForestClassifier,HistGradientBoostingClassifier
import eval2
from eval5 import sessions,labels,THR,SOP
from sop_pipeline import decode_v2,train_stats,judge
P=["S01","S02","S03"]
def feat_win(w,dt,level):
    rot=w[:,:3];acc=w[:,3:6];g=w[:,6:9];rm=np.linalg.norm(rot,axis=1);am=np.linalg.norm(acc,axis=1)
    st=lambda v:[v.mean(),v.std(),v.max(),np.abs(np.diff(v)).mean(),np.percentile(v,90)]
    f=st(rm)+st(am)
    fr,Pw=welch(rm-rm.mean(),fs=1/dt,nperseg=min(len(rm),64))
    f+=[Pw[(fr>=a)&(fr<b)].sum() for a,b in [(0.3,1),(1,2),(2,4),(4,8),(8,20)]]
    f+=list(np.abs(rot).mean(0)/(rm.mean()+1e-6))
    gd=np.linalg.norm(np.diff(g,axis=0),axis=1);f+=[gd.mean(),gd.sum()]+list(np.abs(acc).mean(0)/(am.mean()+1e-6))
    if level>=1:
        pk,_=find_peaks(rm,height=rm.mean(),distance=int(0.15/dt));f+=[len(pk)]
        f+=[skew(rm),kurtosis(rm),skew(am),kurtosis(am),np.abs(np.diff(am)).max()]
        f+=list(rot.std(0)/(rm.std()+1e-6))+list(acc.std(0)/(am.std()+1e-6))
        f+=[np.corrcoef(rot[:,0],rot[:,1])[0,1],np.corrcoef(rot[:,1],rot[:,2])[0,1],np.corrcoef(rot[:,0],rot[:,2])[0,1]]
        f+=[(np.diff(np.sign(rm-rm.mean()))!=0).mean()]
    return np.nan_to_num(np.array(f,float))
def build(s,win,hop,level,ctx):
    X=s["X"];t=s["t"];dt=np.median(np.diff(t));n=int(win/dt);h=int(hop/dt)
    F=[];C=[];E=[]
    for i in range(0,len(t)-n,h):
        w=X[i:i+n];F.append(feat_win(w,dt,level));C.append(t[i+n//2]);E.append(np.linalg.norm(w[:,:3],axis=1).mean())
    F=np.array(F)
    if ctx:
        k=int(ctx/hop);pad=np.pad(F,((k,k),(0,0)),mode="edge")
        F=np.hstack([F,pad[:len(F)],pad[2*k:2*k+len(F)]])   # 앞뒤 ctx초 창 특징 이어붙임
    return F,np.array(C),np.array(E)
def prep(ss,win=1.5,hop=0.25,level=0,ctx=0):
    for s in ss:
        s["F"],s["C"],s["E"]=build(s,win,hop,level,ctx);s["y"]=labels(s,s["C"],s["E"])
def mkfit(name):
    def fit(train):
        X=np.vstack([s["F"] for s in train]);y=np.concatenate([s["y"] for s in train]);k=y>=0
        if name=="et":m=ExtraTreesClassifier(400,random_state=0,n_jobs=-1,min_samples_leaf=2)
        elif name=="etb":m=ExtraTreesClassifier(400,random_state=0,n_jobs=-1,min_samples_leaf=2,class_weight="balanced")
        elif name=="rf":m=RandomForestClassifier(400,random_state=0,n_jobs=-1,min_samples_leaf=2)
        elif name=="hgb":m=HistGradientBoostingClassifier(max_iter=200,learning_rate=0.08,random_state=0)
        return m.fit(X[k],y[k])
    return fit
def evaluate(ss,fit,folds,k=3,reps=3,**kw):
    N={p:[s for s in ss if s["subj"]==p and s["kind"]=="normal"] for p in P}
    D={p:[s for s in ss if s["subj"]==p and s["kind"]=="dist"] for p in P}
    V={p:[s for s in ss if s["subj"]==p and s["kind"] in("swap","skip")] for p in P}
    r=dict(fn=0,nn=0,fd=0,nd=0,det=0,nv=0,typ=0)
    for te in folds:
        tr=[s for p in P if p!=te for s in N[p]+D[p]]
        for rep in range(reps):
            random.seed(rep);idx=list(range(len(N[te])));random.shuffle(idx)
            cal=[N[te][i] for i in idx[:k]];t=[N[te][i] for i in idx[5:]]
            m=fit(tr+cal*3);stt=train_stats(tr+cal)
            for s in t:r["fn"]+=decode_v2(m,s,stt,**kw)!=SOP;r["nn"]+=1
            for s in D[te]:r["fd"]+=decode_v2(m,s,stt,**kw)!=SOP;r["nd"]+=1
            for s in V[te]:q=decode_v2(m,s,stt,**kw);r["det"]+=q!=SOP;r["typ"]+=judge(q)==s["kind"];r["nv"]+=1
    return dict(FAn=r["fn"]/r["nn"],FAd=r["fd"]/r["nd"],det=r["det"]/r["nv"],typ=r["typ"]/r["nv"])
def line(d):return f"정상FA {d['FAn']:.2f} 방해FA {d['FAd']:.2f} 탐지 {d['det']:.2f} 종류 {d['typ']:.2f}"
def cost(d):return d["FAn"]+d["FAd"]+(1-d["det"])+(1-d["typ"])
