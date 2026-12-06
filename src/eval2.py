import glob,os,numpy as np
from common import load_session,COLS
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score
NAMES=["컵","따르기","젓기","뚜껑"]
SOP=[0,1,2,3]
ORDERS={"S01_swap_01":[0,2,1,3],"S01_swap_02":[0,2,1,3],"S01_swap_03":[0,1,3,2],"S01_swap_04":[0,1,3,2],"S01_swap_05":[0,3,1,2],
        "S01_skip_01":[0,1,3],"S01_skip_02":[0,1,3],"S01_skip_03":[0,1,2],"S01_skip_04":[0,1,2],"S01_skip_05":[0,2,3],
        "S02_swap_01":[0,2,1,3],"S02_swap_02":[0,1,3,2],"S02_swap_03":[0,3,1,2],"S02_skip_01":[0,1,3],"S02_skip_02":[0,2,3],"S02_skip_03":[1,2,3],
        "S03_swap_01":[0,2,1,3],"S03_swap_02":[0,1,3,2],"S03_swap_03":[0,3,1,2],"S03_skip_01":[0,1,3],"S03_skip_02":[0,2,3],"S03_skip_03":[1,2,3],
        "S04_swap_01":[0,2,1,3],"S04_swap_02":[0,1,3,2],"S04_swap_03":[0,3,1,2],"S04_skip_01":[0,1,3],"S04_skip_02":[0,2,3],"S04_skip_03":[1,2,3]}
def sessions():
    out=[]
    for d in sorted(glob.glob("data/raw/S0*")):
        n=os.path.basename(d)
        s=load_session(d)
        if s is None: continue
        s["name"]=n
        s["order"]=ORDERS.get(n,SOP)
        s["kind"]="swap" if "swap" in n else "skip" if "skip" in n else "normal"
        s["subj"]=n[:3]; out.append(s)
    return out
def win_feats(X,t,win=1.5,hop=0.25):
    dt=np.median(np.diff(t));n=int(win/dt);h=int(hop/dt);F=[];C=[];E=[]
    for i in range(0,len(t)-n,h):
        w=X[i:i+n]; e=np.linalg.norm(w[:,:3],axis=1)
        F.append(np.concatenate([w.mean(0),w.std(0),w.min(0),w.max(0),np.abs(np.diff(w,axis=0)).mean(0)]))
        C.append(t[i+n//2]);E.append(e.mean())
    return np.array(F),np.array(C),np.array(E)
THR=0.25
def labels(s,C,E):
    P=s["press"];k_n=len(s["order"]);y=np.full(len(C),-1)  # -1 idle, 9 prep/other
    for k in range(k_n):
        a,b=P[k],P[k+1];m=(C>=a)&(C<b);idx=np.where(m)[0]
        started=False;quiet=0;done=False
        for j in idx:
            if E[j]>=THR and not done: started=True;quiet=0;y[j]=s["order"][k]
            elif started and not done:
                quiet+=1; y[j]=-1
                if quiet>=6: done=True
            elif done and E[j]>=THR: y[j]=9
            else: y[j]=-1
    return y
def prep(ss):
    for s in ss: s["F"],s["C"],s["E"]=win_feats(s["X"],s["t"]); s["y"]=labels(s,s["C"],s["E"])
def fit(train):
    X=np.vstack([s["F"] for s in train]);y=np.concatenate([s["y"] for s in train])
    keep=y>=0;return ExtraTreesClassifier(400,random_state=0,n_jobs=-1,min_samples_leaf=2).fit(X[keep],y[keep])
def decode(model,s):
    P=model.predict_proba(s["F"]);cls=model.classes_
    act=s["E"]>=THR;seq=[];cur=None;run=0
    pred=np.where(act,cls[P.argmax(1)],-1)
    # median smooth (window 5) on active labels
    sm=pred.copy()
    for i in range(len(pred)):
        w=pred[max(0,i-2):i+3];v=w[w>=0]
        sm[i]=np.bincount(v).argmax() if len(v) else -1
    runs=[];prev=None;st=0
    for i,v in enumerate(list(sm)+[-2]):
        if v!=prev:
            if prev is not None and prev>=0 and prev!=9 and (i-st)*0.25>=1.0: runs.append(int(prev))
            prev=v;st=i
    seq=[r for k,r in enumerate(runs) if k==0 or r!=runs[k-1]]
    return seq
def report(train,test,title):
    m=fit(train);ok=0;rows=[]
    for s in test:
        seq=decode(m,s);flag=seq!=SOP;truth=s["order"]!=SOP
        rows.append((s["name"],s["order"],seq,flag,truth))
    print("\n==",title);
    TP=sum(r[3] and r[4] for r in rows);FN=sum((not r[3]) and r[4] for r in rows)
    FP=sum(r[3] and (not r[4]) for r in rows);TN=sum((not r[3]) and (not r[4]) for r in rows)
    print(f"이탈 {TP+FN}개 중 잡음 {TP}, 놓침 {FN} | 정상 {FP+TN}개 중 오경보 {FP}, 정상판정 {TN}")
    exact=sum(r[1]==r[2] for r in rows);print(f"읽은 순서가 실제 순서와 완전 일치: {exact}/{len(rows)}")
    for r in rows:
        if r[1]!=r[2]: print("  ",r[0],"실제",[NAMES[i] for i in r[1]],"→ 읽음",[NAMES[i] for i in r[2]])
    return rows
if __name__=="__main__":
    ss=sessions();prep(ss)
    n1=[s for s in ss if s["subj"]=="S01" and s["kind"]=="normal"];n2=[s for s in ss if s["subj"]=="S02"];dev=[s for s in ss if s["kind"]!="normal"]
    print("세션",len(n1),"정상(준석)",len(n2),"정상(시현)",len(dev),"이탈")
    report(n1,n2,"시험1: 준석 정상 20으로 학습 → 처음 보는 사람(시현) 정상 10")
    report(n2,n1+dev,"시험2: 시현 정상 10으로 학습 → 준석 정상 20 + 이탈 10 (처음 보는 사람)")
    # 시험3: 같은 사람, 세션 교차(5-fold) 정상 + 이탈
    import random;random.seed(0);idx=list(range(len(n1)));random.shuffle(idx);folds=[idx[i::4] for i in range(4)]
    allrows=[]
    for f in folds:
        tr=[n1[i] for i in range(len(n1)) if i not in f]+n2;te=[n1[i] for i in f]
        allrows+=report(tr,te,"") if False else []
    m_tr=n1+n2
    # 이탈 판정: 준석 정상 20 + 시현 정상 10으로 학습 → 준석 이탈 10 (학습에 이탈 없음)
    report(m_tr,dev,"시험3: 정상 30개(준석+시현)로 학습 → 준석 이탈 10 (학습에 안 쓴 세션)")
