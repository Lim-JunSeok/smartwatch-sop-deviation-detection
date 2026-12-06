"""발표·보고서용 그림 생성: figs/fig_overlay.png(단계별 신호 겹쳐 보기), fig_session.png(한 세션의 신호와 라벨), fig_kinds.png(정상·순서 바뀜·누락·방해)
라벨은 최종 파이프라인(eval5.labels)과 같다. 사람 이름 대신 S01~S03 표기."""
import os,sys,warnings
import numpy as np,matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));os.chdir(ROOT);sys.path.insert(0,os.path.join(ROOT,"src"))
from exp import sessions,prep
plt.rcParams["font.family"]="AppleGothic";plt.rcParams["axes.unicode_minus"]=False
COL={0:"#3F6697",1:"#C28B3C",2:"#3F7A55",3:"#7A4F7D",9:"#B9B6AC"};NAME={0:"컵",1:"붓기",2:"젓기",3:"뚜껑",9:"기타"}
ss=sessions();prep(ss,level=0,ctx=0);os.makedirs("figs",exist_ok=True)
by={s["name"]:s for s in ss}
def rot(s):
    g=np.linalg.norm(s["X"][:,:3],axis=1);dt=np.median(np.diff(s["t"]));k=max(1,int(0.25/dt))
    return s["t"],np.convolve(g,np.ones(k)/k,"same")
def bands(ax,s,hop=0.25):
    for c,y,e in zip(s["C"],s["y"],s["E"]):
        if y<0:continue
        ax.axvspan(c-hop/2,c+hop/2,color=COL[int(y)],alpha=.28 if y!=9 else .22,lw=0)
def draw(ax,s,title,fs=15):
    t,g=rot(s);bands(ax,s);ax.plot(t,g,color="#1B1D1E",lw=1.1)
    for p in s["press"]:ax.axvline(p,color="#B3382C",ls="--",lw=1)
    ax.set_title(title,fontsize=fs,loc="left");ax.set_ylabel("회전 크기",fontsize=12);ax.tick_params(labelsize=12)
    ax.set_xlim(max(0,s["press"][0]-1.5),s["press"][-1]+2.5)
def legend(fig,y=0.995):
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    h=[Patch(color=COL[k],alpha=.5,label=NAME[k]) for k in (0,1,2,3,9)]+[Line2D([0],[0],color="#B3382C",ls="--",label='"다음" 버튼')]
    fig.legend(handles=h,loc="upper center",ncol=6,fontsize=13,frameon=False,bbox_to_anchor=(0.5,y))
# 1) 한 세션의 신호와 라벨
s=by["S01_s008"];fig,ax=plt.subplots(1,1,figsize=(14,4.6))
draw(ax,s,"정상 세션: 센서 신호(검정)와 단계 라벨(색)");ax.set_xlabel("시간(초)",fontsize=12);legend(fig,1.02)
plt.tight_layout(rect=(0,0,1,.93));plt.savefig("figs/fig_session.png",dpi=110);plt.close()
# 2) 정상·순서 바뀜·누락·방해
pick=[("S01_s008","정상: 컵 → 붓기 → 젓기 → 뚜껑"),("S01_swap_02","순서 바뀜: 컵 → 젓기 → 붓기 → 뚜껑"),("S02_skip_02","누락: 컵 → 젓기 → 뚜껑 (붓기 없음)"),("S03_dist_01","방해: 정상 순서에 단계 사이 딴짓(회색)")]
fig,axs=plt.subplots(4,1,figsize=(14,11))
for ax,(n,t) in zip(axs,pick):draw(ax,by[n],t)
axs[-1].set_xlabel("시간(초)",fontsize=12);legend(fig,1.0);plt.tight_layout(rect=(0,0,1,.95));plt.savefig("figs/fig_kinds.png",dpi=110);plt.close()
# 3) 단계별 신호 겹쳐 보기(시간 정규화, 사람별 색)
PC={"S01":"#3F6697","S02":"#B3382C","S03":"#3F7A55"}
fig,axs=plt.subplots(2,2,figsize=(14,7.6))
for k,ax in zip((0,1,2,3),axs.ravel()):
    for s in ss:
        if s["kind"]!="normal" or s["subj"] not in PC:continue
        idx=np.where(s["y"]==k)[0]
        if len(idx)<2:continue
        a,b=s["C"][idx[0]]-.75,s["C"][idx[-1]]+.75;t,g=rot(s);m=(t>=a)&(t<=b)
        ax.plot((t[m]-a)/(b-a),g[m],color=PC[s["subj"]],alpha=.22,lw=.9)
    ax.set_title(f"{NAME[k]}",fontsize=16,loc="left");ax.tick_params(labelsize=12);ax.set_xlabel("단계 안에서의 시간(0~1)",fontsize=12)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([0],[0],color=PC[p],lw=3,label=p) for p in PC],loc="upper center",ncol=3,fontsize=13,frameon=False,bbox_to_anchor=(0.5,1.0))
plt.tight_layout(rect=(0,0,1,.95));plt.savefig("figs/fig_overlay.png",dpi=110);plt.close()
print("ok",sorted(os.listdir("figs")))
