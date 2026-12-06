from feat_cmp import mk
from eval3 import *
import eval2
from sklearn.metrics import f1_score
ss=sessions()
res={}
for kind,name in [(2,"특징v2")]:
    eval2.win_feats=mk(kind); prep(ss)
    n1=[s for s in ss if s["subj"]=="S01" and s["kind"]=="normal"]; n2=[s for s in ss if s["subj"]=="S02"]
    dev=[s for s in ss if s["kind"]!="normal"]
    for who,base,new in [("새 사람=시현",n1,n2),("새 사람=준석",n2,n1)]:
        for k in [0,1,2,3,5]:
            f1s=[];fp=[];det=[]
            for rep in range(5):
                import random; random.seed(rep); idx=list(range(len(new))); random.shuffle(idx)
                cal=[new[i] for i in idx[:k]]; te=[new[i] for i in idx[5:]]  # 고정 시험 5개 이상
                m=fit(base+cal*3)  # 보정 세션 가중
                X=np.vstack([s["F"] for s in te]);y=np.concatenate([s["y"] for s in te]);kk=y>=0
                f1s.append(f1_score(y[kk],m.predict(X[kk]),average="macro"))
                fp.append(np.mean([decode(m,s)!=SOP for s in te]))
            print(f"{who} 보정 {k}개: 창 macro-F1 {np.mean(f1s):.2f} | 정상 세션 오경보율 {np.mean(fp):.2f}")
