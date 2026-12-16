// Both Qwen lessons run the same small mixers. The dimensions describe the selected checkpoint.
import {seq,grid,tr,dot,map,add,mul,scale,cat,sub,mm,sigmoid,silu,weights,project,norm,softmax,rotate} from './lesson-math.js';
const prod=(m,k,n)=>m+'×'+k+' · '+k+'×'+n+' → '+m+'×'+n;
function attend(log,label,q,k,v,causal,n,headDim) {
  const scores=mm(q,tr(k)), d=q[0].length;
  const real=prod(n,headDim,n);
  log(label+' · 匹配分數',real,'Q 的每一列去比對所有 K。',['Q',q],'·',['Kᵀ',tr(k)],'=',['分數',scores]);
  const scaled=scale(scores,1/Math.sqrt(d));
  log(label+' · 縮放',n+'×'+n,'用頭的維度開根號，避免分數差距過大。',['分數',scores],'÷',['√d',[[Math.sqrt(d)]]],'=',['縮放後',scaled]);
  const mask=map(scaled,(_,i,j) => causal && j>i ? -Infinity : 0);
  const masked=causal ? log(label+' · 擋住未來',n+"×"+n,'右上角加上 −∞，下一步機率就會變成 0。',['縮放後',scaled],'+',['M',mask],'=',['遮罩後',add(scaled,mask)]) : scaled;
  const p=softmax(log,label+' · Softmax',n+'×'+n,masked);
  const y=log(label+' · 讀出內容',prod(n,n,headDim),'每列依照剛剛的比例拿取 V。',['P',p],'·',['V',v],'=',['PV',mm(p,v)]);
  return {p,y};
}

function deltaNet(log,x,seed,{length:L,width:D,values:V,labels},memory=log) {
  const heads=V/128, channels=4096+V;
  const real=`${L}×${D}`, n=norm(log,'進入記憶層前做 RMSNorm',real,x);
  const qkv=project(log,'Q、K、V 投影',`${L}×${D} · ${D}×${channels} → ${L}×${channels}`,n,weights(4,8,seed,.82));
  const z=project(log,'輸出閘 z',`${L}×${D} · ${D}×${V} → ${L}×${V}`,n,weights(4,4,seed+1,.81));
  const a=project(log,'保留舊資訊的參數 a',`${L}×${D} · ${D}×${heads} → ${L}×${heads}`,n,weights(4,2,seed+2,.58));
  const b=project(log,'寫入新資訊的參數 b',`${L}×${D} · ${D}×${heads} → ${L}×${heads}`,n,weights(4,2,seed+3,.58));
  const kernel=map(weights(8,4,seed+4,.32),(v,i,j)=>j===3?v+.8:v);
  const padded=[...grid(3,8,()=>0),...qkv];
  const conv=map(qkv,(_,t,c) => dot(kernel[c],seq(4,j=>padded[t+j][c])));
  log('寬度 4 的逐通道因果卷積',`${channels} 個 1×4 核 → ${L}×${channels}`,'左邊補三個 0。第 t 列每一欄只看自己與前面三列，按從舊到新乘上該欄的四個係數，再加總。',['補零後',padded],['卷積核',kernel],'→',['C',conv]);
  const local=log('讓鄰近資訊通過 SiLU',`${L}×${channels}`,'SiLU(x) = x ⊙ σ(x)，σ(x) = 1/(1+exp(−x))。',['C',conv],'⊙',['σ(C)',map(conv,sigmoid)],'=',['SiLU',map(conv,silu)]);
  const rawQ=sub(local,0,2), rawK=sub(local,2,2), values=sub(local,4,4);
  log('分開查詢、索引和內容',`Q、K 各 ${L}×2048，V 為 ${L}×${V}`,`示範的兩個 V 頭共用一組 Q、K，這個版本每 ${heads/16} 個 V 頭共用一組。`,['Q′',rawQ],['K′',rawK],['V',values]);
  const q0=norm(log,'Q 的 L2 正規化',`每頭 ${L}×128`,rawQ,'l2');
  const q=log('縮小查詢向量',`每頭 ${L}×128`,'正式版除以 √128，小例子除以 √2。',['Q̂',q0],'÷',['√d',[[Math.sqrt(2)]]],'=',['Q',scale(q0,1/Math.sqrt(2))]);
  const k=norm(log,'K 的 L2 正規化',`每頭 ${L}×128`,rawK,'l2');
  const beta=log('更新率 β',`${L}×${heads}`,'β = σ(b)，越接近 1，越願意修正。',['b',b],'→',['β',map(b,sigmoid)]);
  const bias=[[-.45,-.6]], logA=[[-.7,-.3]];
  const plus=map(a,(v,i,j)=>v+bias[0][j]), sp=map(plus,t=>Math.log1p(Math.exp(t)));
  log('把步長變成正數',`${L}×${heads}`,'softplus(u) = ln(1+exp(u))。',['a',a],'+',['偏置',bias],'=',['u',plus],'→',['softplus',sp]);
  const negA=map(logA,v=>-Math.exp(v)), g=map(sp,(v,i,j)=>v*negA[0][j]);
  const alpha=log('保留率 α',`${L}×${heads}`,'g = −exp(A_log) ⊙ softplus(u)，α = exp(g)。',['A_log',logA],'→',['−exp',negA],'⊙',['softplus',sp],'=',['g',g],'→',['α',map(g,Math.exp)]);
  const states=[];
  const outputs=seq(2,h=>{
    let s=grid(2,2,()=>0);
    const history=states[h]=[], v=sub(values,2*h,2);
    const o=q.map((row,t)=>{
      const before=scale(s,alpha[t][h]);
      const old=mm([k[t]],before);
      const diff=add([v[t]],scale(old,-1)), delta=scale(diff,beta[t][h]);
      const change=mm(tr([k[t]]),delta), updated=add(before,change), read=mm([row],updated);
      memory('頭 '+(h+1)+' · 第 '+(t+1)+' 列 '+labels[t],'每頭 S 為 128×128，q、k、v 各 1×128',
        '① 舊記憶先打折。② 用 k 讀舊值，拿 v 減掉它。③ 只寫入 β 比例的差，再用 q 讀新記憶。',
        ['α',[[alpha[t][h]]]],'×',['S 舊',s],'=',['S 折後',before],'↵',
        ['k',[k[t]]],'·',['S 折後',before],'=',['預測',old],'↵',
        ['v',[v[t]]],'−',['預測',old],'=',['差',diff],'↵',
        ['差',diff],'×',['β',[[beta[t][h]]]],'=',['δ',delta],'↵',
        ['kᵀ',tr([k[t]])],'·',['δ',delta],'=',['改動',change],'↵',
        ['S 折後',before],'+',['改動',change],'=',['S 新',updated],'↵',
        ['q',[row]],'·',['S 新',updated],'=',['讀出',read]);
      history.push(updated);
      s=updated;
      return read[0];
    });
    const normalized=norm(memory,'頭 '+(h+1)+' 的輸出 RMSNorm',`每頭 ${L}×128`,o);
    const gate=sub(z,2*h,2);
    return memory('頭 '+(h+1)+' 的輸出閘',`每頭 ${L}×128`,'先做 RMSNorm，再逐項乘 SiLU(z)。',['z',gate],'→',['SiLU(z)',map(gate,silu)],'⊙',['正規化後',normalized],'=',['頭輸出',mul(normalized,map(gate,silu))]);
  });
  const out=project(memory,'並排各頭再投影',`${L}×${V} · ${V}×${D} → ${L}×${D}`,cat(...outputs),weights(4,4,seed+5,.47));
  const u=memory('加回原始輸入',real,'記憶帶來的變化加回這一層的輸入。',['X',x],'+',['O',out],'=',['U',add(x,out)]);
  return {u,states,alpha,beta};
}

function fullAttention(log,x,positions,{length:L,width:D,full:F,kv:K},seed=410) {
  const n=norm(log,'進入注意力前做 RMSNorm',`${L}×${D}`,x);
  const qg=project(log,'每個查詢頭也算一扇閘',`${L}×${D} · ${D}×${2*F} → ${L}×${2*F}`,n,weights(4,32,seed+0,.83));
  const k=project(log,'共用 K',`${L}×${D} · ${D}×${K} → ${L}×${K}`,n,weights(4,8,seed+1,.89));
  const v=project(log,'共用 V',`${L}×${D} · ${D}×${K} → ${L}×${K}`,n,weights(4,8,seed+2,.85));
  const freq=seq(3,j=>1e7**(-2*j/6)), angles=map(positions,(v,i,j)=>v*freq[j]);
  log('M-RoPE 角度',`${L}×32，每頭旋轉 64 維`,'正式版 32 對頻率交錯分給時間、高、寬。示範各一對，ωⱼ = 10000000^(−2j/6)，θ = 位置 ⊙ ω。',['位置',positions],'⊙',['ω',[freq]],'=',['θ',angles]);
  const kr=rotate(log,'M-RoPE · K',`每頭 ${L}×256`,norm(log,'K 的 RMSNorm',`每頭 ${L}×256`,k),angles);
  const attention=[];
  const heads=seq(2,h=>{
    const label='頭 '+(h+1);
    const q=sub(qg,h*16,8), gate=sub(qg,h*16+8,8);
    log(label+' · 分開 Q 和閘',`每頭各 ${L}×256`,'在每個頭內切成兩半。',['Q',q],['gate',gate]);
    const qr=rotate(log,label+' · M-RoPE · Q',`每頭 ${L}×256`,norm(log,label+' · Q 的 RMSNorm',`每頭 ${L}×256`,q),angles);
    const {p,y}=attend(log,label,qr,kr,v,true,L,256);
    attention.push(p);
    return log(label+' · 控制輸出',`每頭 ${L}×256`,'閘用 sigmoid，決定每一欄要送出多少。',['gate',gate],'→',['σ(gate)',map(gate,sigmoid)],'⊙',['PV',y],'=',['頭輸出',mul(y,map(gate,sigmoid))]);
  });
  const o=project(log,'並排兩個頭再投影',`${L}×${F} · ${F}×${D} → ${L}×${D}`,cat(...heads),weights(16,4,seed+3,.55));
  const u=log('加回原始輸入',`${L}×${D}`,'讓看過全段資訊的結果回到原來的向量。',['X',x],'+',['O',o],'=',['U',add(x,o)]);
  return {u,attention};
}

export { attend, deltaNet, fullAttention };
