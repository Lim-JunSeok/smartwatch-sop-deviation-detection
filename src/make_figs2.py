"""보고서용 결과 그래프. 수치는 실험 로그(.audit.out, .dl_all.out, 파이프라인_v2.md의 모델 비교표)에서 옮긴 값이다.
figs/fig_models.png: 모델 비교, figs/fig_learning.png: 학습곡선과 딥러닝 에폭 곡선"""
import os,matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));os.chdir(ROOT);os.makedirs("figs",exist_ok=True)
plt.rcParams["font.family"]="AppleGothic";plt.rcParams["axes.unicode_minus"]=False
BL="#3F6697";GR="#B9B6AC";RD="#B3382C"
# 1) 모델 비교
ml=[("ExtraTrees",.83),("k-NN",.83),("랜덤포레스트",.80),("HistGB",.77),("SVM(RBF)",.75),("LDA",.73),("MLP",.73),("로지스틱회귀",.70),("나이브베이즈",.68),("결정나무",.58)]
dl=[("ExtraTrees+증강",.83),("CNN-LSTM+증강 3배",.75),("CNN+증강 3배",.74),("CNN",.73),("CNN-LSTM",.67),("CNN+증강 6배",.67)]
fig,ax=plt.subplots(1,2,figsize=(14,5.6),gridspec_kw=dict(width_ratios=[1,1]))
n=[a for a,b in ml][::-1];v=[b for a,b in ml][::-1]
ax[0].barh(n,v,color=[BL if x=="ExtraTrees" else GR for x in n]);ax[0].set_xlim(0.4,0.9)
for i,x in enumerate(v):ax[0].text(x+.005,i,f"{x:.2f}",va="center",fontsize=12)
ax[0].set_title("머신러닝 10종 (3명 사람 단위 교차 평가, 창 F1)",fontsize=14,loc="left");ax[0].tick_params(labelsize=12)
n=[a for a,b in dl][::-1];v=[b for a,b in dl][::-1]
ax[1].barh(n,v,color=[BL if x=="ExtraTrees+증강" else GR for x in n]);ax[1].set_xlim(0.4,0.9)
for i,x in enumerate(v):ax[1].text(x+.005,i,f"{x:.2f}",va="center",fontsize=12)
ax[1].set_title("증강과 딥러닝 (S01 시험, 창 F1)",fontsize=14,loc="left");ax[1].tick_params(labelsize=12)
plt.tight_layout();plt.savefig("figs/fig_models.png",dpi=110);plt.close()
# 2) 학습곡선 + 딥러닝 에폭
fig,ax=plt.subplots(1,3,figsize=(15,4.8))
ax[0].plot([1,2],[.782,.843],marker="o",color=BL,lw=2.5);ax[0].set_xticks([1,2]);ax[0].set_ylim(.7,.9)
for x,y in [(1,.782),(2,.843)]:ax[0].text(x,y+.008,f"{y:.2f}",ha="center",fontsize=12)
ax[0].set_title("학습 사람 수 (시험 창 F1)",fontsize=14,loc="left");ax[0].set_xlabel("학습에 쓴 사람 수",fontsize=12)
ax[1].plot([25,50,75,100],[.784,.814,.826,.831],marker="o",color=BL,lw=2.5);ax[1].set_ylim(.7,.9)
for x,y in zip([25,50,75,100],[.784,.814,.826,.831]):ax[1].text(x,y+.008,f"{y:.2f}",ha="center",fontsize=12)
ax[1].set_title("학습 세션 비율 (시험 창 F1)",fontsize=14,loc="left");ax[1].set_xlabel("학습 세션 비율(%)",fontsize=12)
ep=[2,5,10,15,20,30,40]
ax[2].plot(ep,[.91,.96,.98,.99,.99,.99,1.0],color=GR,lw=2,label="CNN 학습");ax[2].plot(ep,[.72,.74,.78,.77,.76,.74,.76],color=BL,lw=2.5,label="CNN 시험")
ax[2].plot(ep,[.90,.95,.97,.97,.98,.99,.98],color=GR,lw=2,ls="--",label="CNN-LSTM 학습");ax[2].plot(ep,[.72,.76,.75,.76,.78,.78,.76],color=RD,lw=2.5,ls="--",label="CNN-LSTM 시험")
ax[2].set_ylim(.65,1.02);ax[2].legend(fontsize=11,frameon=False,loc="center right");ax[2].set_title("딥러닝 에폭별 F1 (3명 평균)",fontsize=14,loc="left");ax[2].set_xlabel("에폭",fontsize=12)
for a in ax:a.tick_params(labelsize=12);a.spines[["top","right"]].set_visible(False)
plt.tight_layout();plt.savefig("figs/fig_learning.png",dpi=110);plt.close();print("ok")
