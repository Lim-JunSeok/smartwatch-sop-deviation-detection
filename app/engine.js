/* 브라우저용 판독 엔진. 파이썬(src/exp.py feat_win/build, src/sop_pipeline.py, server/engine.py)과 같은 계산을 옮긴 것.
   t<=upto 인 센서 데이터만 사용해 1.5초 창 특징 → ExtraTrees → 평활 → 단계 구간 → SOP 비교용 순서를 만든다. */
(function(root){
const WIN=1.5,HOP=0.25,CTX=1.0,THR=0.25,TAU=0.35,LO_F=0.25,HI_F=3;
const COLS=["rotationRateX","rotationRateY","rotationRateZ","accelerationX","accelerationY","accelerationZ","gravityX","gravityY","gravityZ"];
const STEP=["컵","붓기","젓기","뚜껑"];

/* ---------- 모델 ---------- */
let M=null;
function b64ToBytes(s){
  if(typeof Buffer!=="undefined")return new Uint8Array(Buffer.from(s,"base64"));
  const bin=atob(s),n=bin.length,u=new Uint8Array(n);for(let i=0;i<n;i++)u[i]=bin.charCodeAt(i);return u;
}
function loadModel(hdr,b64){
  const bytes=b64ToBytes(b64),buf=bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength),N=hdr.nodes;let o=0;
  const thr=new Float64Array(buf,o,N);o+=N*8;
  const left=new Int32Array(buf,o,N);o+=N*4;
  const right=new Int32Array(buf,o,N);o+=N*4;
  const prob=new Uint16Array(buf,o,N*5);o+=N*10;
  const feat=new Int16Array(buf,o,N);
  M={thr,left,right,prob,feat,off:hdr.offsets,trees:hdr.trees,classes:hdr.classes,stats:hdr.stats};
}
function predictProba(f){           // f: 한 창의 특징 벡터(117)
  const P=[0,0,0,0,0];
  for(let k=0;k<M.trees;k++){
    const base=M.off[k];let n=0;
    while(M.left[base+n]>=0){
      n=(Math.fround(f[M.feat[base+n]])<=M.thr[base+n])?M.left[base+n]:M.right[base+n];
    }
    const p=(base+n)*5;
    for(let c=0;c<5;c++)P[c]+=M.prob[p+c];
  }
  for(let c=0;c<5;c++)P[c]/=65535*M.trees;
  return P;
}

/* ---------- 통계 도우미 ---------- */
const mean=a=>{let s=0;for(let i=0;i<a.length;i++)s+=a[i];return s/a.length};
const std=a=>{const m=mean(a);let s=0;for(let i=0;i<a.length;i++){const d=a[i]-m;s+=d*d}return Math.sqrt(s/a.length)};
const maxOf=a=>{let m=-Infinity;for(const v of a)if(v>m)m=v;return m};
function pct(a,q){const s=Float64Array.from(a).sort(),p=q/100*(s.length-1),lo=Math.floor(p),hi=Math.ceil(p);return s[lo]+(s[hi]-s[lo])*(p-lo)}
function median(a){const s=Float64Array.from(a).sort(),n=s.length;return n%2?s[(n-1)/2]:(s[n/2-1]+s[n/2])/2}
function skew(a){const m=mean(a);let m2=0,m3=0;for(const v of a){const d=v-m;m2+=d*d;m3+=d*d*d}m2/=a.length;m3/=a.length;return m2===0?0:m3/Math.pow(m2,1.5)}
function kurt(a){const m=mean(a);let m2=0,m4=0;for(const v of a){const d=v-m,d2=d*d;m2+=d2;m4+=d2*d2}m2/=a.length;m4/=a.length;return m2===0?0:m4/(m2*m2)-3}
function corr(a,b){const ma=mean(a),mb=mean(b);let sab=0,sa=0,sb=0;for(let i=0;i<a.length;i++){const x=a[i]-ma,y=b[i]-mb;sab+=x*y;sa+=x*x;sb+=y*y}const d=Math.sqrt(sa*sb);return d===0?0:sab/d}
const absDiffMean=a=>{let s=0;for(let i=1;i<a.length;i++)s+=Math.abs(a[i]-a[i-1]);return s/(a.length-1)};
const absDiffMax=a=>{let s=0;for(let i=1;i<a.length;i++){const d=Math.abs(a[i]-a[i-1]);if(d>s)s=d}return s};

/* scipy.signal.welch(x, fs, nperseg=min(len,64)) : hann(주기), 구간 평균 제거, 50% 겹침, density, 단측 */
function welch(x,fs){
  const L=x.length,np=Math.min(L,64),no=Math.floor(np/2),step=np-no,nseg=Math.floor((L-no)/step),nf=Math.floor(np/2)+1;
  const w=new Float64Array(np);let sw2=0;
  for(let i=0;i<np;i++){w[i]=0.5-0.5*Math.cos(2*Math.PI*i/np);sw2+=w[i]*w[i]}
  const scale=1/(fs*sw2),P=new Float64Array(nf),re=new Float64Array(np);
  const cs=new Float64Array(np),sn=new Float64Array(np);
  for(let i=0;i<np;i++){cs[i]=Math.cos(2*Math.PI*i/np);sn[i]=Math.sin(2*Math.PI*i/np)}
  for(let s=0;s<nseg;s++){
    let m=0;for(let i=0;i<np;i++)m+=x[s*step+i];m/=np;
    for(let i=0;i<np;i++)re[i]=(x[s*step+i]-m)*w[i];
    for(let k=0;k<nf;k++){
      let a=0,b=0;for(let i=0;i<np;i++){const j=(k*i)%np;a+=re[i]*cs[j];b-=re[i]*sn[j]}
      P[k]+=(a*a+b*b)*scale;
    }
  }
  for(let k=0;k<nf;k++){P[k]/=nseg;if(k>0&&!(np%2===0&&k===nf-1))P[k]*=2}
  const fr=new Float64Array(nf);for(let k=0;k<nf;k++)fr[k]=k*fs/np;
  return {fr,P};
}
/* scipy.signal.find_peaks(x, height=h, distance=d) 의 봉우리 개수 */
function countPeaks(x,height,dist){
  const pk=[];let i=1;const im=x.length-1;
  while(i<im){
    if(x[i-1]<x[i]){
      let ia=i+1;while(ia<im&&x[ia]===x[i])ia++;
      if(x[ia]<x[i]){pk.push(Math.floor((i+ia-1)/2));i=ia}
    }
    i++;
  }
  let P=pk.filter(p=>x[p]>=height);
  const n=P.length;if(n<=1)return n;
  const keep=new Uint8Array(n).fill(1);
  const order=P.map((p,j)=>j).sort((a,b)=>x[P[a]]-x[P[b]]||a-b);
  for(let q=n-1;q>=0;q--){
    const j=order[q];if(!keep[j])continue;
    let k=j-1;while(k>=0&&P[j]-P[k]<dist){keep[k]=0;k--}
    k=j+1;while(k<n&&P[k]-P[j]<dist){keep[k]=0;k++}
  }
  let c=0;for(let j=0;j<n;j++)c+=keep[j];return c;
}

/* ---------- 창 특징 (feat_win level=1, 39개) ---------- */
function featWin(X,a,n,dt){
  const rot=[[],[],[]],acc=[[],[],[]],rm=new Float64Array(n),am=new Float64Array(n);
  const g=[[],[],[]];
  for(let i=0;i<n;i++){
    const r=X[a+i];
    for(let c=0;c<3;c++){rot[c].push(r[c]);acc[c].push(r[3+c]);g[c].push(r[6+c])}
    rm[i]=Math.hypot(r[0],r[1],r[2]);am[i]=Math.hypot(r[3],r[4],r[5]);
  }
  const st=v=>[mean(v),std(v),maxOf(v),absDiffMean(v),pct(v,90)];
  const f=[...st(rm),...st(am)];
  const rmm=mean(rm),amm=mean(am);
  const x0=Float64Array.from(rm,v=>v-rmm),{fr,P}=welch(x0,1/dt);
  for(const [lo,hi] of [[0.3,1],[1,2],[2,4],[4,8],[8,20]]){let s=0;for(let k=0;k<fr.length;k++)if(fr[k]>=lo&&fr[k]<hi)s+=P[k];f.push(s)}
  for(let c=0;c<3;c++)f.push(mean(rot[c].map(Math.abs))/(rmm+1e-6));
  let gs=0;const gd=[];
  for(let i=1;i<n;i++){const d=Math.hypot(g[0][i]-g[0][i-1],g[1][i]-g[1][i-1],g[2][i]-g[2][i-1]);gd.push(d);gs+=d}
  f.push(gs/gd.length,gs);
  for(let c=0;c<3;c++)f.push(mean(acc[c].map(Math.abs))/(amm+1e-6));
  f.push(countPeaks(rm,rmm,Math.trunc(0.15/dt)));
  f.push(skew(rm),kurt(rm),skew(am),kurt(am),absDiffMax(am));
  const rs=std(rm),as=std(am);
  for(let c=0;c<3;c++)f.push(std(rot[c])/(rs+1e-6));
  for(let c=0;c<3;c++)f.push(std(acc[c])/(as+1e-6));
  f.push(corr(rot[0],rot[1]),corr(rot[1],rot[2]),corr(rot[0],rot[2]));
  let zc=0,prev=Math.sign(rm[0]-rmm);
  for(let i=1;i<n;i++){const s=Math.sign(rm[i]-rmm);if(s!==prev)zc++;prev=s}
  f.push(zc/(n-1));
  return f.map(v=>Number.isFinite(v)?v:0);
}
/* build(): 창 자르기 + 앞뒤 CTX초 창 특징 이어붙임 */
function build(t,X,k){            // k: 사용할 샘플 수(t[:k])
  const d=[];for(let i=1;i<k;i++)d.push(t[i]-t[i-1]);
  const dt=median(d),n=Math.trunc(WIN/dt),h=Math.trunc(HOP/dt),F=[],C=[],E=[];
  for(let i=0;i<k-n;i+=h){
    F.push(featWin(X,i,n,dt));C.push(t[i+Math.floor(n/2)]);
    let e=0;for(let j=0;j<n;j++){const r=X[i+j];e+=Math.hypot(r[0],r[1],r[2])}E.push(e/n);
  }
  const q=Math.trunc(CTX/HOP),m=F.length,F2=[];
  for(let i=0;i<m;i++)F2.push([...F[i],...F[Math.max(0,i-q)],...F[Math.min(m-1,i+q)]]);
  return {F:F2,C,E};
}

/* ---------- 판독 ---------- */
function analyze(t,X,upto){
  let k=0;while(k<t.length&&t[k]<=upto)k++;
  const empty={win:{t:[],label:[],active:[],conf:[],p:[]},steps:[],seq:[],used:upto};
  if(k<3)return empty;
  {const d=[];for(let i=1;i<k;i++)d.push(t[i]-t[i-1]);if(k<Math.trunc(WIN/median(d))+2)return empty}
  const {F,C,E}=build(t,X,k);if(!F.length)return empty;
  const raw=F.map(predictProba),m=raw.length,sm=[];
  for(let i=0;i<m;i++){const o=[0,0,0,0,0],a=Math.max(0,i-2),b=Math.min(m,i+3);for(let j=a;j<b;j++)for(let c=0;c<5;c++)o[c]+=raw[j][c];for(let c=0;c<5;c++)o[c]/=(b-a);sm.push(o)}
  const lab=[],conf=[],act=[];
  for(let i=0;i<m;i++){let b=0;for(let c=1;c<5;c++)if(sm[i][c]>sm[i][b])b=c;lab.push(M.classes[b]);conf.push(sm[i][b]);act.push(E[i]>=THR)}
  const runs=[];let i=0;
  while(i<m){
    if(!act[i]){i++;continue}
    let j=i;while(j<m&&act[j]&&lab[j]===lab[i])j++;
    let s=0;for(let q=i;q<j;q++)s+=conf[q];runs.push([lab[i],i,j,s/(j-i)]);i=j;
  }
  const best={};
  for(const [c,a,b,cf] of runs){
    if(c===9)continue;const len=b-a,[lo,hi]=M.stats[String(c)];
    if(len<lo*LO_F||len>hi*HI_F||cf<TAU)continue;
    const w=len*cf;if(!(c in best)||w>best[c].w)best[c]={c,a,b,cf,w};
  }
  const steps=Object.values(best).sort((x,y)=>x.a-y.a).map(r=>({step:r.c,start:+(C[r.a]-HOP/2).toFixed(2),end:+(C[Math.min(r.b,m)-1]+HOP/2).toFixed(2),conf:+r.cf.toFixed(2)}));
  return {win:{t:C.map(v=>+v.toFixed(2)),label:lab,active:act,conf:conf.map(v=>+v.toFixed(2)),p:sm.map(r=>r.map(v=>+v.toFixed(3)))},steps,seq:steps.map(s=>s.step),used:upto};
}

/* ---------- Sensor Logger zip 읽기 (브라우저, 라이브러리 없이) ---------- */
async function parseZip(ab){
  const dv=new DataView(ab),u8=new Uint8Array(ab);let e=ab.byteLength-22;
  while(e>=0&&dv.getUint32(e,true)!==0x06054b50)e--;
  if(e<0)throw new Error("zip 형식이 아닙니다");
  const cnt=dv.getUint16(e+10,true);let p=dv.getUint32(e+16,true);const ent={};
  for(let i=0;i<cnt;i++){
    const meth=dv.getUint16(p+10,true),nl=dv.getUint16(p+28,true),el=dv.getUint16(p+30,true),cl=dv.getUint16(p+32,true);
    let csz=dv.getUint32(p+20,true),lo=dv.getUint32(p+42,true);const usz=dv.getUint32(p+24,true);
    if(csz===0xFFFFFFFF||usz===0xFFFFFFFF||lo===0xFFFFFFFF){   // zip64: 실제 크기·위치는 extra(0x0001)에 8바이트씩
      let q=p+46+nl;const end=q+el;
      while(q+4<=end){
        const id=dv.getUint16(q,true),sz=dv.getUint16(q+2,true);
        if(id===1){
          let r=q+4;
          if(usz===0xFFFFFFFF)r+=8;
          if(csz===0xFFFFFFFF){csz=Number(dv.getBigUint64(r,true));r+=8}
          if(lo===0xFFFFFFFF){lo=Number(dv.getBigUint64(r,true))}
          break;
        }
        q+=4+sz;
      }
    }
    const name=new TextDecoder().decode(u8.subarray(p+46,p+46+nl)).split("/").pop();
    ent[name]={meth,csz,lo};p+=46+nl+el+cl;
  }
  const read=async nm=>{
    const z=ent[nm];if(!z)throw new Error(nm+" 없음");
    const ds=30+dv.getUint16(z.lo+26,true)+dv.getUint16(z.lo+28,true),raw=u8.subarray(z.lo+ds,z.lo+ds+z.csz);
    if(z.meth===0)return new TextDecoder().decode(raw);
    const s=new Blob([raw]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
    return new TextDecoder().decode(await new Response(s).arrayBuffer());
  };
  const txt=await read("WristMotion.csv"),lines=txt.split(/\r?\n/),hd=lines[0].split(",");
  const it=hd.indexOf("seconds_elapsed"),ic=COLS.map(c=>hd.indexOf(c));
  if(it<0||ic.some(v=>v<0))throw new Error("WristMotion.csv 열이 맞지 않습니다");
  const t=[],X=[];
  for(let i=1;i<lines.length;i++){if(!lines[i])continue;const r=lines[i].split(",");t.push(+r[it]);X.push(ic.map(j=>+r[j]))}
  const t0=t[0];return {t:t.map(v=>v-t0),X};
}

const api={STEP,COLS,loadModel,analyze,parseZip,build,predictProba,featWin,b64ToBytes};
root.Engine=api;
if(typeof module!=="undefined"&&module.exports)module.exports=api;
})(typeof window!=="undefined"?window:globalThis);
