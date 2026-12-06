import glob,os,random,numpy as np
from align2 import load2
import eval2
from eval2 import ORDERS,SOP,THR,fit,NAMES
from feat_cmp import mk
from decode2 import decode_burst
from sklearn.metrics import f1_score
def sessions():
    out=[]
    for d in sorted(glob.glob("data/raw/S0*")):
        s=load2(d)
        if s is None: continue
        n=os.path.basename(d);s["order"]=ORDERS.get(n,SOP);s["subj"]=n[:3]
        s["kind"]="dist" if "dist" in n else "swap" if "swap" in n else "skip" if "skip" in n else "normal"
        if len(s["press"])!=len(s["order"])+1: print("프리셋 수 불일치",n,len(s["press"]));continue
        out.append(s)
    return out
def labels(s,C,E,first=2.5):
    P=s["press"];y=np.full(len(C),-1);act=E>=THR;y[act]=9   # 기본: 움직임=기타(9), 정지=-1
    n=len(s["order"]);ends=list(P[1:])
    for j in range(n):
        a,b=P[j],ends[j];idx=np.where((C>=a)&(C<b))[0]
        if not len(idx):continue
        # 프리셋 직후 first초 안에서 시작하는 첫 덩어리만 이 단계 (사이 정지 4창=1초면 덩어리 끝)
        i=0;
        while i<len(idx) and not(act[idx[i]] and C[idx[i]]<a+first): i+=1
        quiet=0
        while i<len(idx):
            if act[idx[i]]: y[idx[i]]=s["order"][j];quiet=0
            else:
                quiet+=1
                if quiet>4:break
            i+=1
    return y
def pre(ss,kind=2):
    f=mk(kind)
    for s in ss: s["F"],s["C"],s["E"]=f(s["X"],s["t"]);s["y"]=labels(s,s["C"],s["E"])
def score(m,te):
    return np.mean([decode_burst(m,s)!=SOP for s in te])
if __name__=="__main__":
    ss=sessions();pre(ss)
    n1=[s for s in ss if s["subj"]=="S01" and s["kind"]=="normal"];n2=[s for s in ss if s["subj"]=="S02"];dev=[s for s in ss if s["kind"]!="normal"]
    print("세션",len(n1),len(n2),len(dev),"라벨",{c:int((np.concatenate([s['y'] for s in ss])==c).sum()) for c in [-1,0,1,2,3,9]})
    def wf1(tr,te):
        m=fit(tr);X=np.vstack([s["F"] for s in te]);y=np.concatenate([s["y"] for s in te]);k=y>=0
        return f1_score(y[k],m.predict(X[k]),average="macro")
    print("창 macro-F1: 준석→시현 %.2f | 시현→준석 %.2f | 같은사람 %.2f"%(wf1(n1,n2),wf1(n2,n1),wf1(n1[:14]+n2,n1[14:])))
    for who,base,new in [("새 사람=시현",n1,n2),("새 사람=준석",n2,n1)]:
        for k in [0,1,3,5]:
            r=[];f=[]
            for rep in range(5):
                random.seed(rep);idx=list(range(len(new)));random.shuffle(idx)
                cal=[new[i] for i in idx[:k]];te=[new[i] for i in idx[5:]]
                m=fit(base+cal*3);r.append(score(m,te))
                X=np.vstack([s["F"] for s in te]);y=np.concatenate([s["y"] for s in te]);kk=y>=0;f.append(f1_score(y[kk],m.predict(X[kk]),average="macro"))
            print(f"{who} 보정 {k}개: 창F1 {np.mean(f):.2f} | 정상 오경보율 {np.mean(r):.2f}")
    random.seed(0);idx=list(range(20));random.shuffle(idx);fp=[];det=[];ex=[]
    for f in [idx[i::4] for i in range(4)]:
        m=fit([n1[i] for i in range(20) if i not in f]+n2);te=[n1[i] for i in f]
        fp.append(score(m,te));det.append(np.mean([decode_burst(m,s)!=SOP for s in dev]));ex.append(np.mean([decode_burst(m,s)==s["order"] for s in te+dev]))
    print("같은 사람(준석) 4-fold: 정상 오경보 %.2f | 이탈 탐지 %.2f | 순서 정확 복원 %.2f"%(np.mean(fp),np.mean(det),np.mean(ex)))

def decode_runs(m,s,k=5,minrun=6):
    P=m.predict_proba(s["F"]);cls=np.array(m.classes_);act=s["E"]>=THR
    pred=np.where(act,cls[P.argmax(1)],-1);sm=pred.copy()
    for i in range(len(pred)):
        if not act[i]:continue
        w=pred[max(0,i-k//2):i+k//2+1];w=w[w>=0];sm[i]=np.bincount(w).argmax() if len(w) else -1
    runs=[];prev=None;st=0
    for i,v in enumerate(list(sm)+[-2]):
        if v!=prev:
            if prev is not None and prev>=0 and prev!=9 and i-st>=minrun:runs.append(int(prev))
            prev=v;st=i
    return [r for q,r in enumerate(runs) if q==0 or r!=runs[q-1]]
def evaluate(dec):
    ss=sessions();pre(ss)
    n1=[s for s in ss if s["subj"]=="S01" and s["kind"]=="normal"];n2=[s for s in ss if s["subj"]=="S02"];dev=[s for s in ss if s["kind"]!="normal"]
    res={}
    for who,base,new in [("시현",n1,n2),("준석",n2,n1)]:
        for k in [0,3,5]:
            r=[]
            for rep in range(5):
                random.seed(rep);idx=list(range(len(new)));random.shuffle(idx)
                m=fit(base+[new[i] for i in idx[:k]]*3);te=[new[i] for i in idx[5:]]
                r.append(np.mean([dec(m,s)!=SOP for s in te]))
            print(f"새 사람={who} 보정 {k}개: 정상 오경보율 {np.mean(r):.2f}")
    random.seed(0);idx=list(range(20));random.shuffle(idx);R=[]
    for f in [idx[i::4] for i in range(4)]:
        m=fit([n1[i] for i in range(20) if i not in f]+n2);te=[n1[i] for i in f]
        R.append((np.mean([dec(m,s)!=SOP for s in te]),np.mean([dec(m,s)!=SOP for s in dev]),np.mean([dec(m,s)==s["order"] for s in te+dev])))
    print("같은 사람 4-fold: 정상 오경보 %.2f | 이탈 탐지 %.2f | 순서 정확 복원 %.2f"%tuple(np.mean(R,0)))
