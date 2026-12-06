"""연달아(정지 없이) 촬영한 C 세션 점검. 학습=S01~S04(정상+방해), 시험=data/raw/C*. 설정은 final_test와 동일.
EXPECT에 실제 순서를 적으면 맞았는지 비교한다. 없으면 읽은 순서만 출력."""
import glob
from aug import *
from sop_pipeline import STEP
from align2 import load2
FIX=dict(tau=0.35,lo_f=0.25,hi_f=3)
# 세션 이름 → 실제 순서(단계 번호 0컵 1붓기 2젓기 3뚜껑). 정상은 생략하면 SOP
EXPECT={}
ss=sessions();prep(ss,level=1,ctx=1.0)
one=lambda n:build(n,1.5,0.25,1,1.0)
add_aug(ss,3,one)
C=[]
for d in sorted(glob.glob("data/raw/C*")):
    s=load2(d)
    if s is None: print("로딩 실패",d);continue
    s["order"]=EXPECT.get(s["name"],SOP);s["subj"]="C";s["kind"]="normal";C.append(s)
for s in C: s["F"],s["C"],s["E"]=one(s)   # 판독에는 라벨 불필요(이탈은 눌림 수가 달라 라벨 규칙이 안 맞음)
nm=lambda q:"→".join(STEP[i] for i in q) or "(없음)"
tr=[s for s in ss if s["kind"] in("normal","dist")]
X=np.vstack([s["F"] for s in expand(tr)]);y=np.concatenate([s["y"] for s in expand(tr)])
m=ExtraTreesClassifier(400,min_samples_leaf=2,class_weight="balanced",random_state=0,n_jobs=-1).fit(X[y>=0],y[y>=0])
stt=train_stats(tr)
for s in C:
    q=decode_v2(m,s,stt,**FIX)
    print(f"{s['name']:12s} 눌림 {len(s['press'])}회 길이 {s['t'][-1]:.0f}s → 읽음 {nm(q)}  [{judge(q)}]  기대 {nm(s['order'])} {'O' if q==s['order'] else 'X'}")
