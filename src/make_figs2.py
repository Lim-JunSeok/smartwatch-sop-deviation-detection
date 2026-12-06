"""보고서용 결과 그래프. 수치는 실험 로그(.audit.out, 파이프라인_v2.md의 모델 비교표)에서 옮긴 값이다.
figs/fig_models.png: 모델 비교와 증강 효과, figs/fig_learning.png: 학습곡선"""
import os,matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));os.chdir(ROOT);os.makedirs("figs",exist_ok=True)
plt.rcParams["font.family"]="AppleGothic";plt.rcParams["axes.unicode_minus"]=False
BL="#3F6697";GR="#B9B6AC";RD="#B3382C"
# 1) 모델 비교
ml=[("ExtraTrees",.83),("k-NN",.83),("랜덤포레스트",.80),("HistGB",.77),("SVM(RBF)",.75),("LDA",.73),("MLP",.73),("로지스틱회귀",.70),("나이브베이즈",.68),("결정나무",.58)]
aug=[("ExtraTrees",.18),("ExtraTrees+증강 3배",.11)]
fig,ax=plt.subplots(1,2,figsize=(14,5.6),gridspec_kw=dict(width_ratios=[1,1]))
n=[a for a,b in ml][::-1];v=[b for a,b in ml][::-1]
ax[0].barh(n,v,color=[BL if x=="ExtraTrees" else GR for x in n]);ax[0].set_xlim(0.4,0.9)
for i,x in enumerate(v):ax[0].text(x+.005,i,f"{x:.2f}",va="center",fontsize=12)
ax[0].set_title("머신러닝 10종 (3명 사람 단위 교차 평가, 창 F1)",fontsize=14,loc="left");ax[0].tick_params(labelsize=12)
n=[a for a,b in aug];v=[b for a,b in aug]
ax[1].barh(n,v,color=[GR,BL]);ax[1].set_xlim(0,0.25)
for i,x in enumerate(v):ax[1].text(x+.003,i,f"{x:.2f}",va="center",fontsize=12)
ax[1].set_title("증강 효과 (S01 시험, dev 오류 합, 낮을수록 좋음)",fontsize=14,loc="left");ax[1].tick_params(labelsize=12)
plt.tight_layout();plt.savefig("figs/fig_models.png",dpi=110);plt.close()
# 2) 학습곡선
fig,ax=plt.subplots(1,2,figsize=(11,4.8))
ax[0].plot([1,2],[.782,.843],marker="o",color=BL,lw=2.5);ax[0].set_xticks([1,2]);ax[0].set_ylim(.7,.9)
for x,y in [(1,.782),(2,.843)]:ax[0].text(x,y+.008,f"{y:.2f}",ha="center",fontsize=12)
ax[0].set_title("학습 사람 수 (시험 창 F1)",fontsize=14,loc="left");ax[0].set_xlabel("학습에 쓴 사람 수",fontsize=12)
ax[1].plot([25,50,75,100],[.784,.814,.826,.831],marker="o",color=BL,lw=2.5);ax[1].set_ylim(.7,.9)
for x,y in zip([25,50,75,100],[.784,.814,.826,.831]):ax[1].text(x,y+.008,f"{y:.2f}",ha="center",fontsize=12)
ax[1].set_title("학습 세션 비율 (시험 창 F1)",fontsize=14,loc="left");ax[1].set_xlabel("학습 세션 비율(%)",fontsize=12)
for a in ax:a.tick_params(labelsize=12);a.spines[["top","right"]].set_visible(False)
plt.tight_layout();plt.savefig("figs/fig_learning.png",dpi=110);plt.close();print("ok")
