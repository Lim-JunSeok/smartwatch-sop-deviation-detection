"""창 단위 혼동행렬·단계별 정밀도/재현율. 사람 단위 시험: S01~S03은 서로를 시험(나머지 두 명으로 학습), S04는 S01~S03으로 학습.
모델은 보고서와 같은 ExtraTrees 400그루 leaf 2, 증강 3배, 보정 없음. 정지 구간(라벨 -1)은 제외."""
import os,sys,json,warnings
import numpy as np,matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));os.chdir(ROOT);sys.path.insert(0,os.path.join(ROOT,"src"))
from aug import *
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support,f1_score
plt.rcParams["font.family"]="AppleGothic";plt.rcParams["axes.unicode_minus"]=False
ss=sessions();prep(ss,level=1,ctx=1.0)
one=lambda n:build(n,1.5,0.25,1,1.0)
add_aug(ss,3,one)
CL=[0,1,2,3,9];NM=["컵","붓기","젓기","뚜껑","기타"]
def fit(tr):
    X=np.vstack([s["F"] for s in expand(tr)]);y=np.concatenate([s["y"] for s in expand(tr)])
    return ExtraTreesClassifier(400,min_samples_leaf=2,class_weight="balanced",random_state=0,n_jobs=-1).fit(X[y>=0],y[y>=0])
Y=[];P=[];per={}
for test in ["S01","S02","S03","S04"]:
    train_p=[p for p in ["S01","S02","S03"] if p!=test]
    tr=[s for s in ss if s["subj"] in train_p and s["kind"] in("normal","dist")]
    te=[s for s in ss if s["subj"]==test]
    m=fit(tr)
    y=np.concatenate([s["y"] for s in te]);X=np.vstack([s["F"] for s in te]);k=y>=0
    p=m.predict(X[k]);Y.append(y[k]);P.append(p)
    per[test]=dict(n=int(k.sum()),macroF1=round(float(f1_score(y[k],p,average="macro")),3),train=train_p)
    print(test,per[test],flush=True)
Y=np.concatenate(Y);P=np.concatenate(P)
cm=confusion_matrix(Y,P,labels=CL);pr,rc,f1,sup=precision_recall_fscore_support(Y,P,labels=CL,zero_division=0)
rows=[dict(cls=NM[i],precision=round(float(pr[i]),3),recall=round(float(rc[i]),3),f1=round(float(f1[i]),3),n=int(sup[i])) for i in range(5)]
out=dict(per_person=per,per_class=rows,confusion=cm.tolist(),macroF1=round(float(f1_score(Y,P,average="macro")),3),accuracy=round(float((Y==P).mean()),3),windows=int(len(Y)))
json.dump(out,open("figs/metrics.json","w"),ensure_ascii=False,indent=1)
print(json.dumps(out,ensure_ascii=False,indent=1))
fig,ax=plt.subplots(1,1,figsize=(7.6,6.4));rn=cm/cm.sum(1,keepdims=True)
ax.imshow(rn,cmap="Blues",vmin=0,vmax=1)
for i in range(5):
    for j in range(5):ax.text(j,i,f"{rn[i,j]*100:.0f}%\n({cm[i,j]})",ha="center",va="center",fontsize=13,color="white" if rn[i,j]>.55 else "#1B1D1E")
ax.set_xticks(range(5));ax.set_xticklabels(NM,fontsize=14);ax.set_yticks(range(5));ax.set_yticklabels(NM,fontsize=14)
ax.set_xlabel("모델 예측",fontsize=14);ax.set_ylabel("실제 라벨",fontsize=14)
ax.set_title(f"창 단위 혼동행렬 (사람 단위 시험 4명, 창 {len(Y)}개)",fontsize=15)
plt.tight_layout();plt.savefig("figs/fig_confusion.png",dpi=110);plt.close()
