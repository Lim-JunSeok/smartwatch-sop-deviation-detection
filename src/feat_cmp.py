from eval3 import *
import eval2
from sklearn.metrics import f1_score
from scipy.signal import welch
ss=sessions()
def mk(kind):
    def wf(X,t,win=1.5,hop=0.25):
        dt=np.median(np.diff(t));n=int(win/dt);h=int(hop/dt);F=[];C=[];E=[]
        for i in range(0,len(t)-n,h):
            w=X[i:i+n]; rot=w[:,:3]; acc=w[:,3:6]; g=w[:,6:9]
            rm=np.linalg.norm(rot,axis=1); am=np.linalg.norm(acc,axis=1)
            def st(v): return [v.mean(),v.std(),v.max(),np.abs(np.diff(v)).mean(),np.percentile(v,90)]
            f=st(rm)+st(am)
            if kind>=1:
                fr,P=welch(rm-rm.mean(),fs=1/dt,nperseg=min(len(rm),64)); 
                bands=[(0.3,1),(1,2),(2,4),(4,8),(8,20)]
                f+=[P[(fr>=a)&(fr<b)].sum() for a,b in bands]
                f+=list(np.abs(rot).mean(0)/(rm.mean()+1e-6))   # 회전축 비율(방향 불변에 가까움)
            if kind>=2:
                gd=np.linalg.norm(np.diff(g,axis=0),axis=1); f+=[gd.mean(),gd.sum()]  # 자세 '변화량'(절대 자세 X)
                f+=list(np.abs(acc).mean(0)/(am.mean()+1e-6))
            F.append(f);C.append(t[i+n//2]);E.append(rm.mean())
        return np.array(F),np.array(C),np.array(E)
    return wf
if __name__=="__main__":
    for kind,name in [(0,"크기만"),(1,"+주파수·축비율"),(2,"+자세변화량")]:
        eval2.win_feats=mk(kind); prep(ss)
        n1=[s for s in ss if s["subj"]=="S01" and s["kind"]=="normal"]; n2=[s for s in ss if s["subj"]=="S02"]
        r=[]
        for tr,te in [(n1,n2),(n2,n1)]:
            m=fit(tr);X=np.vstack([s["F"] for s in te]);y=np.concatenate([s["y"] for s in te]);k=y>=0
            r.append(f1_score(y[k],m.predict(X[k]),average="macro"))
        m=fit(n1[:14]);X=np.vstack([s["F"] for s in n1[14:]]);y=np.concatenate([s["y"] for s in n1[14:]]);k=y>=0
        r.append(f1_score(y[k],m.predict(X[k]),average="macro"))
        print(f"{name}: 준석→시현 {r[0]:.2f} | 시현→준석 {r[1]:.2f} | 같은사람 {r[2]:.2f}")
