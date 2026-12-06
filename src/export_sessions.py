"""앱의 내장 세션 목록 생성: S01 연속 촬영 C01~C15, 새 사람(S05) 재촬영 P01~P10. 모델은 건드리지 않는다. 출력: app/sessions_data.js"""
import sys,os,glob,json,base64,warnings
warnings.filterwarnings("ignore")
import numpy as np
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));os.chdir(ROOT);sys.path.insert(0,"server")
import engine
S=[]
c=sorted(glob.glob("data/연달아/2026-10-05_*.zip"))
names_c=[f"C{i:02d}_normal" if i<=10 else f"C{i:02d}_x" for i in range(1,len(c)+1)]
p=sorted(f for f in glob.glob("data/연달아/2026-10-07_*.zip") if os.path.basename(f)>="2026-10-07_03-26")
names_p=[f"P{i:02d}_normal" if i<=6 else f"P{i:02d}_x" for i in range(1,len(p)+1)]
EXCL={"P04_normal","P07_x"}   # 발표 때 파일 올리기로 쓰는 시연용 2개는 내장하지 않는다
for f,n in [(f,n) for f,n in list(zip(c,names_c))+list(zip(p,names_p)) if n not in EXCL]:
    t,X,_=engine.parse_zip(open(f,"rb").read())
    S.append(dict(name=n,n=len(t),t=base64.b64encode(t.astype(np.float64).tobytes()).decode(),X=base64.b64encode(X.astype(np.float64).tobytes()).decode()))
open("app/sessions_data.js","w").write("window.SESSIONS="+json.dumps(S)+";\n")
print(len(S),"개 세션,",round(os.path.getsize("app/sessions_data.js")/1e6,1),"MB")
