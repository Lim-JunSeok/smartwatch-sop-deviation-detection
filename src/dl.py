import numpy as np,torch,torch.nn as nn
torch.set_num_threads(4)
DEV='mps' if torch.backends.mps.is_available() else 'cpu'
L=75
def raw_windows(s,win=1.5,hop=0.25,ctx=1.0):
    X=s["X"][:,:6];t=s["t"];dt=np.median(np.diff(t));n=int(win/dt);h=int(hop/dt);out=[];C=[];E=[]
    grid=np.linspace(0,n-1,L)
    for i in range(0,len(t)-n,h):
        w=X[i:i+n];out.append(np.stack([np.interp(grid,np.arange(n),w[:,c]) for c in range(6)]));C.append(t[i+n//2]);E.append(np.linalg.norm(X[i:i+n,:3],axis=1).mean())
    W=np.array(out);k=int(ctx/hop);pad=np.pad(W,((k,k),(0,0),(0,0)),mode="edge")
    F=np.concatenate([pad[:len(W)],W,pad[2*k:2*k+len(W)]],axis=1)   # (창,18,75)
    return F.reshape(len(F),-1),np.array(C),np.array(E)
class Net(nn.Module):
    def __init__(s,ch=18,nc=5):
        super().__init__()
        s.f=nn.Sequential(nn.Conv1d(ch,32,5,padding=2),nn.BatchNorm1d(32),nn.ReLU(),nn.MaxPool1d(2),
                          nn.Conv1d(32,64,5,padding=2),nn.BatchNorm1d(64),nn.ReLU(),nn.MaxPool1d(2),
                          nn.Conv1d(64,64,3,padding=1),nn.BatchNorm1d(64),nn.ReLU(),nn.AdaptiveAvgPool1d(1))
        s.h=nn.Sequential(nn.Dropout(0.3),nn.Linear(64,nc))
    def forward(s,x):return s.h(s.f(x).squeeze(-1))
class NetLSTM(nn.Module):
    """CNN으로 짧은 구간 특징을 뽑고(시간축 유지) LSTM으로 시간 순서를 읽음"""
    def __init__(s,ch=18,nc=5):
        super().__init__()
        s.f=nn.Sequential(nn.Conv1d(ch,32,5,padding=2),nn.BatchNorm1d(32),nn.ReLU(),nn.MaxPool1d(2),
                          nn.Conv1d(32,64,5,padding=2),nn.BatchNorm1d(64),nn.ReLU(),nn.MaxPool1d(2))
        s.l=nn.LSTM(64,64,batch_first=True,bidirectional=True)
        s.h=nn.Sequential(nn.Dropout(0.3),nn.Linear(128,nc))
    def forward(s,x):
        z=s.f(x).transpose(1,2);o,_=s.l(z);return s.h(o.mean(1))
class CNN:
    classes_=np.array([0,1,2,3,9])
    def __init__(s,epochs=20,seed=0,arch='cnn'):s.ep=epochs;s.seed=seed;s.arch=arch
    def fit(s,X,y):
        torch.manual_seed(s.seed);X=X.reshape(len(X),18,L).astype(np.float32);s.sd=X.std((0,2),keepdims=True)+1e-6;X=X/s.sd
        yi=np.searchsorted(s.classes_,y);w=len(yi)/(5*np.bincount(yi,minlength=5).clip(1))
        dv='cpu' if s.arch=='lstm' else DEV
        s.m=NetLSTM() if s.arch=='lstm' else Net();opt=torch.optim.AdamW(s.m.parameters(),2e-3,weight_decay=1e-3);lossf=nn.CrossEntropyLoss(weight=torch.tensor(w,dtype=torch.float32).to(dv))
        s.m.to(dv);Xt=torch.tensor(X).to(dv);yt=torch.tensor(yi).to(dv);n=len(X)
        for e in range(s.ep):
            s.m.train();p=torch.randperm(n,device=dv)
            for i in range(0,n,128):
                b=p[i:i+128];opt.zero_grad();lossf(s.m(Xt[b]),yt[b]).backward();opt.step()
        s.m.cpu();del Xt,yt,opt,lossf,p
        import gc;gc.collect()
        if DEV=='mps':torch.mps.empty_cache()
        return s
    def predict_proba(s,F):
        s.m.eval();X=(F.reshape(len(F),18,L).astype(np.float32)/s.sd)
        with torch.no_grad():return torch.softmax(s.m(torch.tensor(X)),1).numpy()
    def predict(s,F):return s.classes_[s.predict_proba(F).argmax(1)]
