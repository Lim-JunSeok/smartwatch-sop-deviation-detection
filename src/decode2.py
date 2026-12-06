from feat_cmp import mk
from eval3 import *
import eval2, random
from sklearn.metrics import f1_score
GAP=4; MINLEN=4   # 창 0.25s 단위: 1.0s 이상 멈추면 덩어리 분리, 1.0s 미만 덩어리 무시
def decode_burst(m,s):
    P=m.predict_proba(s["F"]);cls=list(m.classes_);act=s["E"]>=THR
    bursts=[];i=0;n=len(act)
    while i<n:
        if act[i]:
            j=i;last=i
            while j<n and (act[j] or j-last<=GAP):
                if act[j]: last=j
                j+=1
            bursts.append((i,last+1));i=last+1
        else:i+=1
    seq=[]
    for a,b in bursts:
        if b-a<MINLEN:continue
        c=cls[P[a:b].mean(0).argmax()]
        if c!=9: seq.append(int(c))
    return [r for k,r in enumerate(seq) if k==0 or r!=seq[k-1]]
def score(m,te,dev):
    fp=np.mean([decode_burst(m,s)!=SOP for s in te])
    tp=np.mean([decode_burst(m,s)!=s["order"] for s in dev])*0  # placeholder
    det=np.mean([decode_burst(m,s)!=SOP for s in dev])
    ex=np.mean([decode_burst(m,s)==s["order"] for s in te+dev])
    return fp,det,ex
if __name__=="__main__":
    ss=sessions();eval2.win_feats=mk(2);prep(ss)
    n1=[s for s in ss if s["subj"]=="S01" and s["kind"]=="normal"];n2=[s for s in ss if s["subj"]=="S02"];dev=[s for s in ss if s["kind"]!="normal"]
    print("새 사람=시현 (학습: 준석 정상 + 시현 보정 k개) / 이탈 10개는 준석 것이라 학습에 준석 정상만 사용")
    for k in [0,1,3,5]:
        r=[]
        for rep in range(5):
            random.seed(rep);idx=list(range(10));random.shuffle(idx)
            cal=[n2[i] for i in idx[:k]];te=[n2[i] for i in idx[5:]]
            m=fit(n1+cal*3);r.append(score(m,te,[])[0])
        print(f" 보정 {k}개: 시현 정상 오경보율 {np.mean(r):.2f}")
    print("같은 사람(준석) 4-fold: 정상 오경보율 / 이탈 탐지율 / 순서 정확 복원율")
    random.seed(0);idx=list(range(20));random.shuffle(idx);R=[]
    for f in [idx[i::4] for i in range(4)]:
        tr=[n1[i] for i in range(20) if i not in f]+n2;te=[n1[i] for i in f]
        m=fit(tr);R.append(score(m,te,dev))
    R=np.array(R);print(" 오경보 %.2f | 탐지 %.2f | 복원 %.2f"%tuple(R.mean(0)))
