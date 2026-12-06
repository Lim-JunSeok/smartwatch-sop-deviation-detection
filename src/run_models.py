from exp import *
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score
MODELS={
 "로지스틱회귀":lambda:make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=0.5,class_weight="balanced")),
 "선형판별(LDA)":lambda:make_pipeline(StandardScaler(),LinearDiscriminantAnalysis()),
 "나이브베이즈":lambda:make_pipeline(StandardScaler(),GaussianNB()),
 "k-NN":lambda:make_pipeline(StandardScaler(),KNeighborsClassifier(15)),
 "SVM(RBF)":lambda:make_pipeline(StandardScaler(),SVC(C=3,probability=True,class_weight="balanced",random_state=0)),
 "결정나무":lambda:DecisionTreeClassifier(min_samples_leaf=5,class_weight="balanced",random_state=0),
 "랜덤포레스트":lambda:RandomForestClassifier(300,min_samples_leaf=2,class_weight="balanced",random_state=0,n_jobs=-1),
 "ExtraTrees(균형)":lambda:ExtraTreesClassifier(400,min_samples_leaf=2,class_weight="balanced",random_state=0,n_jobs=-1),
 "HistGB":lambda:HistGradientBoostingClassifier(max_iter=200,learning_rate=0.08,class_weight="balanced",random_state=0),
 "MLP(작은 신경망)":lambda:make_pipeline(StandardScaler(),MLPClassifier((64,32),alpha=1e-3,max_iter=400,early_stopping=True,random_state=0)),
}
def mk(name):
    def fit(train):
        X=np.vstack([s["F"] for s in train]);y=np.concatenate([s["y"] for s in train]);k=y>=0
        return MODELS[name]().fit(X[k],y[k])
    return fit
ss=sessions();prep(ss,level=1,ctx=1.0)
N={p:[s for s in ss if s["subj"]==p and s["kind"]=="normal"] for p in P}
def winf1(fit):
    r=[]
    for te in P:
        m=fit([s for p in P if p!=te for s in N[p]]);X=np.vstack([s["F"] for s in N[te]]);y=np.concatenate([s["y"] for s in N[te]]);k=y>=0
        r.append(f1_score(y[k],m.predict(X[k]),average="macro"))
    return np.mean(r)
print(f"{'모델':16s}{'창F1(보정없음)':>12s} | 준석(dev)                       | 3명 전체 (보정3개)",flush=True)
for name in MODELS:
    t0=time.time();fit=mk(name)
    try:
        f1=winf1(fit);dev=evaluate(ss,fit,["S01"]);al=evaluate(ss,fit,P)
        print(f"{name:16s}{f1:12.2f} | {line(dev)} | {line(al)}  [{time.time()-t0:.0f}s] cost_dev={cost(dev):.2f}",flush=True)
    except Exception as e:print(name,"실패",e,flush=True)
