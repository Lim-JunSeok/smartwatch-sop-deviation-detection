from decode2 import *
import eval2
ANCHOR=1.2  # 시작 프리셋 후 이 시간 안의 움직임은 책상 탁 치기(앵커) → 기타(9)로 라벨
def labels2(s,C,E):
    P=s["press"];y=np.full(len(C),-1)
    for k in range(len(s["order"])):
        a,b=P[k],P[k+1];idx=np.where((C>=a)&(C<b))[0];started=False;quiet=0;done=False
        for j in idx:
            act=E[j]>=THR
            if k==0 and C[j]<a+ANCHOR: y[j]=9 if act else -1; continue
            if act and not done: started=True;quiet=0;y[j]=s["order"][k]
            elif started and not done:
                quiet+=1;y[j]=-1
                if quiet>=6:done=True
            elif done and act: y[j]=9
            else:y[j]=-1
    # 마지막 프리셋('끝') 이후 활동도 기타
    idx=np.where((C>=P[len(s["order"])])&(E>=THR))[0]; y[idx]=9
    return y
eval2.labels=labels2
def pre(ss,kind=2):
    eval2.win_feats=mk(kind)
    for s in ss: s["F"],s["C"],s["E"]=eval2.win_feats(s["X"],s["t"]); s["y"]=labels2(s,s["C"],s["E"])
if __name__=="__main__":
    import collections
    ss=sessions();pre(ss)
    n1=[s for s in ss if s["subj"]=="S01" and s["kind"]=="normal"];n2=[s for s in ss if s["subj"]=="S02"];dev=[s for s in ss if s["kind"]!="normal"]
    print("라벨 분포",{c:int((np.concatenate([s['y'] for s in ss])==c).sum()) for c in [-1,0,1,2,3,9]})
    from sklearn.metrics import f1_score
    def wf1(tr,te):
        m=fit(tr);X=np.vstack([s["F"] for s in te]);y=np.concatenate([s["y"] for s in te]);k=y>=0
        return f1_score(y[k],m.predict(X[k]),average="macro")
    print("창 macro-F1: 준석→시현 %.2f | 시현→준석 %.2f | 같은사람 %.2f"%(wf1(n1,n2),wf1(n2,n1),wf1(n1[:14]+n2,n1[14:])))
    print("새 사람=시현, 보정 k개 → 시현 정상 오경보율")
    for k in [0,1,3,5]:
        r=[]
        for rep in range(5):
            random.seed(rep);idx=list(range(10));random.shuffle(idx)
            cal=[n2[i] for i in idx[:k]];te=[n2[i] for i in idx[5:]]
            r.append(score(fit(n1+cal*3),te,[])[0])
        print(f" 보정 {k}개: {np.mean(r):.2f}")
    random.seed(0);idx=list(range(20));random.shuffle(idx);R=[]
    for f in [idx[i::4] for i in range(4)]:
        tr=[n1[i] for i in range(20) if i not in f]+n2;te=[n1[i] for i in f]
        R.append(score(fit(tr),te,dev))
    R=np.array(R);print("같은 사람(준석) 4-fold: 정상 오경보 %.2f | 이탈 탐지 %.2f | 순서 정확 복원 %.2f"%tuple(R.mean(0)))
