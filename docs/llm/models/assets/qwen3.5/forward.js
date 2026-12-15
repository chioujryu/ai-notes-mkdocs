// The browser and the tests use the same operations. No checkpoint is loaded.
// Every row in the notebook captures the operands *at the time of calculation*.
export const words = ['〈圖始〉','〈圖〉','〈圖終〉','這張','收據','已付款','嗎','？','答：','是','否'];
export const ids = [0,1,1,2,3,4,5,6,7,8];
export const officialIds = [248053,...Array(72).fill(248056),248054,138031,96150,99717,96221,100861,102897,10992,96517,4960];
export const officialPositions = officialIds.map((id,i)=>{
  if(id===248056) return [1,1+Math.floor((i-1)/12),1+(i-1)%12];
  return Array(3).fill(i===0?0:i-60);
});

const seq = (n, f) => Array.from({length:n}, (_,i) => f(i));
const grid = (m,n,f) => seq(m, i => seq(n,j => f(i,j)));
const tr = x => grid(x[0].length, x.length, (i,j) => x[j][i]);
const sum = a => a.reduce((s,v) => s+v,0);
const dot = (a,b) => sum(a.map((v,j) => v*b[j]));
const map = (x,f) => x.map((r,i) => r.map((v,j) => f(v,i,j)));
const add = (x,y) => map(x,(v,i,j) => v+y[i][j]);
const mul = (x,y) => map(x,(v,i,j) => v*y[i][j]);
const scale = (x,c) => map(x,v => v*c);
const cat = (...xs) => xs[0].map((_,i) => xs.flatMap(x => x[i]));
const sub = (x,start,n) => x.map(r => r.slice(start,start+n));

// Show a dot product at checkpoint dimensions without allocating a billion weights.
// Repeat the small matrices, sharing each coefficient across its copies along K.
// The viewer sees a few entries, but every displayed output sums all K terms.
export function productPreview({real,items}) {
  if(items[1]!=='·'||items[0][0]==='one-hot') return null;
  const match=/^(m|\d+)×(\d+) · (\d+)×(\d+) →/.exec(real);
  if(!match)return null;
  const a=items[0][1], b=items[2][1];
  const m=match[1]==='m'?a.length:Number(match[1]), k=Number(match[2]), n=Number(match[4]);
  if(k!==Number(match[3])||k<b.length) throw Error('原尺寸內積維度不符');
  const left=(i,j)=>a[i%a.length][j%b.length];
  function right(i,j) {
    const source=i%b.length;
    const copies=1+Math.floor((k-1-source)/b.length);
    return b[source][j%b[0].length]/copies;
  }
  function value(i,j) {
    let acc=0;
    for(let p=0;p<k;p++) acc+=left(i,p)*right(p,j);
    return acc;
  }
  const indices=l=>l>4?[0,1,null,l-1]:seq(l,i=>i);
  const sample=(name,r,c,f)=>[name,indices(r).map(i=>indices(c).map(j=>
    i===null?(j===null?'⋱':'⋮'):j===null?'…':f(i,j)
  )),r+'×'+c];
  return [sample('A',m,k,left),'·',sample('B',k,n,right),'=',sample('C',m,n,value)];
}
function mm(x,w) {
  if (x[0].length !== w.length) throw new Error('矩陣內側維度不同');
  const columns = tr(w);
  return x.map(r => columns.map(c => dot(r,c)));
}
const sigmoid = x => 1/(1+Math.exp(-x));
const silu = x => x*sigmoid(x);
const tanhGelu = x => x*(1+Math.tanh(Math.sqrt(2/Math.PI)*(x+0.044715*x**3)))/2;
// erf via its convergent power series for the small merger inputs in this example.
function gelu(x) {
  const z = x/Math.SQRT2;
  let term=z, s=z;
  for (let n=1;n<=45;n++) {term *= -z*z/n; s += term/(2*n+1);}
  return x*(0.5+s/Math.sqrt(Math.PI));
}
function weights(m,n,seed,gain=1) {
  // Small deterministic, rounded parameters. They do not depend on the image.
  let state = seed;
  return grid(m,n,() => {
    state = (Math.imul(1664525,state)+1013904223) >>> 0;
    return Math.round((state/2147483648-1)*gain*100)/100;
  });
}

function recorder(book,key) {
  const lines = book[key] = [];
  return (title,real,rule,...items) => {
    lines.push({title,real,rule,items});
    return items.at(-1)[1];
  };
}

function project(log,title,real,x,w,bias) {
  const y = mm(x,w);
  log(title,real,'每一橫列各做一次投影。先看中間兩個維度有沒有對上。',['X',x],'·',['W',w],'=',['XW',y]);
  if (!bias) return y;
  return log(title+' · 加偏置',real.split('→').at(-1),'每一列都加同一個 b。',['XW',y],'+',['b',bias],'=',['Y',map(y,(v,i,j) => v+bias[0][j])]);
}

function norm(log,title,real,x,mode='rms') {
  const ln = mode==='ln', l2 = mode==='l2', d=x[0].length;
  const mean = x.map(r => [sum(r)/d]);
  const centered = ln ? map(x,(v,i) => v-mean[i][0]) : x;
  if (ln) log(title+' · 先扣平均',real,'μ = 每一列的平均。',['X',x],'−',['μ',mean],'=',['X−μ',centered]);
  const squares = map(centered,v => v*v);
  const s = squares.map(r => [sum(r)/(l2?1:d)]);
  const den = map(s,v => Math.sqrt(v+1e-6));
  const y = map(centered,(v,i) => v/den[i][0]);
  const gain = [Array(d).fill(1)];
  const bias = [Array(d).fill(0)];
  log(title+' · 算分母',real,(l2?'加總平方值':'取平方值的平均')+'，加 0.000001，再開根號。',['平方',squares],'→',[l2?'平方和':'平均平方',s],'→',['分母',den]);
  return log(title+' · 除以分母',real,l2?'每個向量都除以自己的長度。':ln?'用 γ = 1、偏置 = 0。':'用有效倍率 γ = 1，讓你看清楚正規化的效果。',
    [ln?'X−μ':'X',centered],'÷',['分母',den],
    ...(!l2?['=',['標準化',y],'↵',['標準化',y],'⊙',['γ',gain]]:[]),
    ...(ln?['=',['縮放後',y],'↵',['縮放後',y],'+',['偏置',bias]]:[]),'=',['Y',y]);
}

function softmax(log,title,real,x) {
  const peak = x.map(r => [Math.max(...r)]);
  const shift = map(x,(v,i) => v-peak[i][0]);
  const exp = map(shift, Math.exp), total = exp.map(r => [sum(r)]);
  log(title+' · 移到安全範圍',real,'每列先減掉最大值，避免指數太大。',['分數',x],'−',['最大值',peak],'=',['差',shift]);
  return log(title+' · 轉成機率',real,'先取 exp，再除以同列的總和。exp(−∞) = 0。',['exp(差)',exp],'÷',['列和',total],'=',['P',map(exp,(v,i) => v/total[i][0])]);
}

function rotate(log,title,real,x,angles) {
  const half=angles[0].length, cos=map(angles,Math.cos), sin=map(angles,Math.sin);
  const a=sub(x,0,half), b=sub(x,half,half);
  const u=add(mul(a,cos),scale(mul(b,sin),-1)), v=add(mul(b,cos),mul(a,sin));
  log(title+' · 旋轉一對座標',real,'先把旋轉區切成前半 a、後半 b。角度用弧度。',['a',a],['b',b],['θ',angles],['cos θ',cos],['sin θ',sin]);
  return log(title+' · 接回原順序',real,'u = a ⊙ cos θ − b ⊙ sin θ，v = b ⊙ cos θ + a ⊙ sin θ。剩下的欄原樣接回。',['u',u],['v',v],...(x[0].length>2*half?[['不旋轉',sub(x,2*half,x[0].length)]]:[]),'→',['旋轉後',cat(u,v,sub(x,2*half,x[0].length))]);
}

function attend(log,label,q,k,v,causal) {
  const scores=mm(q,tr(k)), d=q[0].length;
  const real=causal?'83×256 · 256×83 → 83×83':'288×72 · 72×288 → 288×288';
  log(label+' · 匹配分數',real,'Q 的每一列去比對所有 K。',['Q',q],'·',['Kᵀ',tr(k)],'=',['分數',scores]);
  const scaled=scale(scores,1/Math.sqrt(d)), n=causal?83:288;
  log(label+' · 縮放',n+'×'+n,'用頭的維度開根號，避免分數差距過大。',['分數',scores],'÷',['√d',[[Math.sqrt(d)]]],'=',['縮放後',scaled]);
  const mask=map(scaled,(_,i,j) => causal && j>i ? -Infinity : 0);
  const masked=causal ? log(label+' · 擋住未來','83×83','右上角加上 −∞，下一步機率就會變成 0。',['縮放後',scaled],'+',['M',mask],'=',['遮罩後',add(scaled,mask)]) : scaled;
  const p=softmax(log,label+' · Softmax',n+'×'+n,masked);
  const y=log(label+' · 讀出內容',causal?'83×83 · 83×256 → 83×256':'288×288 · 288×72 → 288×72','每列依照剛剛的比例拿取 V。',['P',p],'·',['V',v],'=',['PV',mm(p,v)]);
  return {p,y};
}

// A 4 × 8 crop, one check mark inside a pair of fixed fields.
export function receipt(left) {
  const tick=['0000','0001','1010','0100'];
  return grid(4,8,(i,j) => tick[i][j%4]==='1' && (j<4)===left ? [16,80,64] : [255,255,255]);
}

export function encode(image) {
  const book={};
  let log=recorder(book,'pixels');
  const rgb=seq(3,c => map(image,p => p[c]));
  const channels=rgb.map((x,c) => {
    const z=scale(x,1/255);
    return log('RGB'[c]+' 通道','192×384','先除以 255，再減 0.5、除以 0.5。',['像素',x],'→',['0 到 1',z],'→',['標準化',map(z,v => (v-0.5)/0.5)]);
  });
  const coords=seq(8,i => [Math.floor((i%4)/2),2*Math.floor(i/4)+i%2]);
  const patches=coords.map(([h,w]) => channels.flatMap(channel => {
    const frame=seq(4,i => channel[h*2+Math.floor(i/2)][w*2+i%2]);
    return [...frame,...frame];
  }));
  log('按合併順序切八塊','288×1536','左邊四塊先排完，再排右邊。每個通道按「時間、高、寬」攤平。靜態圖的兩幀相同。',['位置 (h,w)',coords],'→',['P',patches]);

  log=recorder(book,'patch');
  const patch=project(log,'Patch Embedding','288×1536 · 1536×1152 → 288×1152',patches,weights(24,4,11,.23),weights(1,4,12,.12));
  const corners=weights(4,4,13,.45);
  const coeff=coords.map(([i,j]) => [(1-i)*(1-j/3),(1-i)*j/3,i*(1-j/3),i*j/3]);
  const pos=log('把位置表拉到圖片大小','48×48×1152 → 288×1152','小例子用 2×2 個角點。每個位置按到四角的距離做雙線性插值。',['四角比例',coeff],'·',['位置表',corners],'=',['Epos',mm(coeff,corners)]);
  const x=log('補上位置','288×1152','同樣的墨水，出現在左右兩格會得到不同表示。',['PW+b',patch],'+',['Epos',pos],'=',['X',add(patch,pos)]);

  log=recorder(book,'vision');
  const real='288×1152', a=norm(log,'LayerNorm 1',real,x,'ln');
  const qkv=project(log,'一起算 Q、K、V','288×1152 · 1152×3456 → 288×3456',a,weights(4,12,14,.5),weights(1,12,15,.09));
  const q=sub(qkv,0,4), k=sub(qkv,4,4), v=sub(qkv,8,4);
  log('拆出三份','各 16 頭，每頭 288×72','小例子只有一頭。分別取前、中、後四欄。',['Q',q],['K',k],['V',v]);
  const qr=rotate(log,'空間 RoPE · Q','288×72',q,coords);
  const kr=rotate(log,'空間 RoPE · K','288×72',k,coords);
  const att=attend(log,'看整張圖',qr,kr,v,false);
  const out=project(log,'合併視覺頭再投影','288×1152 · 1152×1152 → 288×1152',att.y,weights(4,4,16,.43),weights(1,4,17,.07));
  const u=log('第一次殘差',real,'原來的局部線索也要留下。',['X',x],'+',['O',out],'=',['U',add(x,out)]);
  const b=norm(log,'LayerNorm 2',real,u,'ln');
  const up=project(log,'視覺 MLP 升維','288×1152 · 1152×4304 → 288×4304',b,weights(4,8,18,.38),weights(1,8,19,.06));
  const act=log('GELU 的 tanh 近似','288×4304','0.5x · [1 + tanh(√(2/π) · (x + 0.044715x³))]。',['x',up],'→',['GELU',map(up,tanhGelu)]);
  const down=project(log,'視覺 MLP 降維','288×4304 · 4304×1152 → 288×1152',act,weights(8,4,20,.35),weights(1,4,21,.08));
  const hidden=log('第二次殘差',real,'把新特徵加回來。正式版整個視覺區塊做 27 次。',['U',u],'+',['MLP',down],'=',['H',add(u,down)]);

  log=recorder(book,'merge');
  const hn=norm(log,'合併之前做 LayerNorm',real,hidden,'ln');
  const joined=log('四列接成一列','288×1152 → 72×4608','四個相鄰 patch 接起來，元素總數不變。',['H′',hn],'→',['拼接',seq(2,i => hn.slice(4*i,4*i+4).flat())]);
  const mix=project(log,'混合四塊資訊','72×4608 · 4608×4608 → 72×4608',joined,weights(16,16,22,.31),weights(1,16,23,.08));
  const nonlin=log('合併器的 GELU','72×4608','這裡用 x · Φ(x)，Φ(x) 是標準常態的累積機率。',['x',mix],'→',['GELU',map(mix,gelu)]);
  const visual=project(log,'對齊語言模型的寬度','72×4608 · 4608×4096 → 72×4096',nonlin,weights(16,4,24,.48),weights(1,4,25,.08));

  log=recorder(book,'tokens');
  const table=weights(words.length,4,31,.65);
  const lookup=grid(ids.length,words.length,(i,j) => Number(ids[i]===j));
  log('每個 ID 指向一列','1×83 → 83×248320（概念）','小詞表按上方順序從 0 編號。1 表示選這列。實際程式直接查表，省下大張 one-hot。',['ID',[ids]],'→',['one-hot',lookup]);
  const tokens=log('把 ID 換成向量','83×248320 · 248320×4096 → 83×4096','先查整串，預留給圖片的兩列下一步才換掉。',['one-hot',lookup],'·',['詞表 E',table],'=',['文字嵌入',mm(lookup,table)]);
  log=recorder(book,'fusion');
  const fused=log('替換圖片占位符','83×4096，替換其中 72×4096','只換掉第 2、3 列，不另外增加序列長度。',['文字嵌入',tokens],['視覺向量',visual],'→',['X₀',tokens.map((r,i) => ids[i]===1 ? visual[i-1] : r)]);
  const positions=ids.map((_,i) => i===2?[1,1,2]:[i,i,i]);
  log('排出時間、高、寬','3×1×83','文字三軸相同。兩格圖在同一時間、同一高度，寬度位置差一格。這裡轉置成每列一個 token。',['(t,h,w)',positions]);
  return {book,patches,visual,fused,positions,visionAttention:att.p};
}

function deltaNet(log,x,seed) {
  const real='83×4096', n=norm(log,'進入記憶層前做 RMSNorm',real,x);
  const qkv=project(log,'Q、K、V 投影','83×4096 · 4096×12288 → 83×12288',n,weights(4,8,seed,.82));
  const z=project(log,'輸出閘 z','83×4096 · 4096×8192 → 83×8192',n,weights(4,4,seed+1,.81));
  const a=project(log,'保留舊資訊的參數 a','83×4096 · 4096×64 → 83×64',n,weights(4,2,seed+2,.58));
  const b=project(log,'寫入新資訊的參數 b','83×4096 · 4096×64 → 83×64',n,weights(4,2,seed+3,.58));
  const kernel=map(weights(8,4,seed+4,.32),(v,i,j)=>j===3?v+.8:v);
  const padded=[...grid(3,8,()=>0),...qkv];
  const conv=map(qkv,(_,t,c) => dot(kernel[c],seq(4,j=>padded[t+j][c])));
  log('寬度 4 的逐通道因果卷積','12288 個 1×4 核 → 83×12288','左邊補三個 0。第 t 列每一欄只看自己與前面三列，按從舊到新乘上該欄的四個係數，再加總。',['補零後',padded],['卷積核',kernel],'→',['C',conv]);
  const local=log('讓鄰近資訊通過 SiLU','83×12288','SiLU(x) = x ⊙ σ(x)，σ(x) = 1/(1+exp(−x))。',['C',conv],'⊙',['σ(C)',map(conv,sigmoid)],'=',['SiLU',map(conv,silu)]);
  const rawQ=sub(local,0,2), rawK=sub(local,2,2), values=sub(local,4,4);
  log('分開查詢、索引和內容','Q、K 各 83×2048，V 為 83×8192','示範的兩個 V 頭共用一組 Q、K，正式版是四個 V 頭共用一組。',['Q′',rawQ],['K′',rawK],['V',values]);
  const q0=norm(log,'Q 的 L2 正規化','每頭 83×128',rawQ,'l2');
  const q=log('縮小查詢向量','每頭 83×128','正式版除以 √128，小例子除以 √2。',['Q̂',q0],'÷',['√d',[[Math.sqrt(2)]]],'=',['Q',scale(q0,1/Math.sqrt(2))]);
  const k=norm(log,'K 的 L2 正規化','每頭 83×128',rawK,'l2');
  const beta=log('更新率 β','83×64','β = σ(b)，越接近 1，越願意修正。',['b',b],'→',['β',map(b,sigmoid)]);
  const bias=[[-.45,-.6]], logA=[[-.7,-.3]];
  const plus=map(a,(v,i,j)=>v+bias[0][j]), sp=map(plus,t=>Math.log1p(Math.exp(t)));
  log('把步長變成正數','83×64','softplus(u) = ln(1+exp(u))。',['a',a],'+',['偏置',bias],'=',['u',plus],'→',['softplus',sp]);
  const negA=map(logA,v=>-Math.exp(v)), g=map(sp,(v,i,j)=>v*negA[0][j]);
  const alpha=log('保留率 α','83×64','g = −exp(A_log) ⊙ softplus(u)，α = exp(g)。',['A_log',logA],'→',['−exp',negA],'⊙',['softplus',sp],'=',['g',g],'→',['α',map(g,Math.exp)]);
  const states=[];
  const outputs=seq(2,h=>{
    let s=grid(2,2,()=>0);
    const history=states[h]=[], v=sub(values,2*h,2);
    const o=q.map((row,t)=>{
      const before=scale(s,alpha[t][h]);
      const old=mm([k[t]],before);
      const diff=add([v[t]],scale(old,-1)), delta=scale(diff,beta[t][h]);
      const change=mm(tr([k[t]]),delta), updated=add(before,change), read=mm([row],updated);
      log('頭 '+(h+1)+' · 第 '+(t+1)+' 列 '+words[ids[t]],'每頭 S 為 128×128，q、k、v 各 1×128',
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
    const normalized=norm(log,'頭 '+(h+1)+' 的輸出 RMSNorm','每頭 83×128',o);
    const gate=sub(z,2*h,2);
    return log('頭 '+(h+1)+' 的輸出閘','每頭 83×128','先做 RMSNorm，再逐項乘 SiLU(z)。',['z',gate],'→',['SiLU(z)',map(gate,silu)],'⊙',['正規化後',normalized],'=',['頭輸出',mul(normalized,map(gate,silu))]);
  });
  const out=project(log,'並排各頭再投影','83×8192 · 8192×4096 → 83×4096',cat(...outputs),weights(4,4,seed+5,.47));
  const u=log('加回原始輸入',real,'記憶帶來的變化加回這一層的輸入。',['X',x],'+',['O',out],'=',['U',add(x,out)]);
  return {u,states,alpha,beta};
}

function fullAttention(log,x,positions) {
  const n=norm(log,'進入注意力前做 RMSNorm','83×4096',x);
  const qg=project(log,'每個查詢頭也算一扇閘','83×4096 · 4096×16384 → 83×16384',n,weights(4,32,410,.83));
  const k=project(log,'共用 K','83×4096 · 4096×512 → 83×512',n,weights(4,8,411,.89));
  const v=project(log,'共用 V','83×4096 · 4096×512 → 83×512',n,weights(4,8,412,.85));
  const freq=seq(3,j=>1e7**(-2*j/6)), angles=map(positions,(v,i,j)=>v*freq[j]);
  log('M-RoPE 角度','83×32，每頭旋轉 64 維','正式版 32 對頻率交錯分給時間、高、寬。示範各一對，ωⱼ = 10000000^(−2j/6)，θ = 位置 ⊙ ω。',['位置',positions],'⊙',['ω',[freq]],'=',['θ',angles]);
  const kr=rotate(log,'M-RoPE · K','每頭 83×256',norm(log,'K 的 RMSNorm','每頭 83×256',k),angles);
  const attention=[];
  const heads=seq(2,h=>{
    const label='頭 '+(h+1);
    const q=sub(qg,h*16,8), gate=sub(qg,h*16+8,8);
    log(label+' · 分開 Q 和閘','每頭各 83×256','在每個頭內切成兩半。',['Q',q],['gate',gate]);
    const qr=rotate(log,label+' · M-RoPE · Q','每頭 83×256',norm(log,label+' · Q 的 RMSNorm','每頭 83×256',q),angles);
    const {p,y}=attend(log,label,qr,kr,v,true);
    attention.push(p);
    return log(label+' · 控制輸出','每頭 83×256','閘用 sigmoid，決定每一欄要送出多少。',['gate',gate],'→',['σ(gate)',map(gate,sigmoid)],'⊙',['PV',y],'=',['頭輸出',mul(y,map(gate,sigmoid))]);
  });
  const o=project(log,'並排兩個頭再投影','83×8192 · 8192×4096 → 83×4096',cat(...heads),weights(16,4,413,.55));
  const u=log('加回原始輸入','83×4096','讓看過全段資訊的結果回到原來的向量。',['X',x],'+',['O',o],'=',['U',add(x,o)]);
  return {u,attention};
}

function experts(log,u,seed) {
  const n=norm(log,'進入專家前做 RMSNorm','83×4096',u);
  const logits=project(log,'路由器打分數','83×4096 · 4096×512 → 83×512',n,weights(4,3,seed,.61));
  const p=softmax(log,'路由器','83×512',logits);
  const indices=p.map(r => [0,1,2].sort((a,b)=>r[b]-r[a]).slice(0,2));
  const kept=map(p,(v,i,j) => indices[i].includes(j)?v:0);
  const sums=kept.map(r=>[sum(r)]);
  const routes=log('留下前兩名，重新分配比例','83×512 → 83×10（選中項）','專家從 0 開始編號。只留下前兩名，再除以兩者的機率和。為了看清楚，沒選的欄保留 0。',['排名',indices],['保留',kept],'÷',['列和',sums],'=',['權重',map(kept,(v,i)=>v/sums[i][0])]);
  const shared=project(log,'共享專家的獨立開關','83×4096 · 4096×1 → 83×1',n,weights(4,1,seed+1,.5));
  const gate=log('共享專家不參加排名','83×1','每一列都會走這條路。',['開關',shared],'→',['σ',map(shared,sigmoid)]);
  let routed=grid(n.length,4,()=>0), common;
  for (let e=0;e<4;e++) {
    const name=e===3?'共享專家':'專家 '+e;
    const selected=n.map((_,i)=>i).filter(i=>e===3||routes[i][e]>0);
    if (!selected.length) continue;
    const rows=selected.map(i=>n[i]), factors=selected.map(i=>[e===3?gate[i][0]:routes[i][e]]);
    const size=e===3?'83':'m';
    const real=size+'×4096 · 4096×1024 → '+size+'×1024';
    log(name+' · 分派工作',size+'×4096','m 是這個專家分到的列數。這裡的原始列號從 1 起算。',['列號',[selected.map(i=>i+1)]],['權重',factors],['輸入',rows]);
    const w=seed+10+3*e;
    const a=project(log,name+' · gate',real,rows,weights(4,3,w,.56));
    const b=project(log,name+' · up',real,rows,weights(4,3,w+1,.53));
    const mix=log(name+' · SwiGLU',size+'×1024','先讓 gate 做 SiLU，再和 up 逐項相乘。',['gate',a],'⊙',['σ(gate)',map(a,sigmoid)],'=', ['SiLU',map(a,silu)],'↵',['SiLU',map(a,silu)],'⊙',['up',b],'=',['中間值',mul(map(a,silu),b)]);
    const result=project(log,name+' · down',size+'×1024 · 1024×4096 → '+size+'×4096',mix,weights(3,4,w+2,.5));
    const weighted=log(name+' · 乘上分配比例',size+'×4096','每一列乘上自己分到的權重。',['專家輸出',result],'⊙',['比例',factors],'=',['貢獻',map(result,(v,i)=>v*factors[i][0])]);
    if (e===3) common=weighted;
    else {
      const placed=grid(n.length,4,()=>0);
      selected.forEach((idx,i)=>{placed[idx]=weighted[i];});
      routed=log(name+' · 放回原列','83×4096','沒被選到的列補 0，再跟前面的專家相加。',['已累加',routed],'+',['放回後',placed],'=',['路由結果',add(routed,placed)]);
    }
  }
  const out=log('合併兩條路','83×4096','共享專家另外加，不參與前兩名的歸一化。',['路由合計',routed],'+',['共享貢獻',common],'=',['MoE',add(routed,common)]);
  const y=log('本層最後一次殘差','83×4096','下一層會收到這一整張表。',['U',u],'+',['MoE',out],'=',['Y',add(u,out)]);
  return {y,routes,gate};
}

export function forward(image) {
  const encoded=encode(image);
  const {book,positions}=encoded;
  const layers=[];
  let x=encoded.fused;
  for (let i=1;i<=4;i++) {
    const mix=i<4 ? deltaNet(recorder(book,'gdn'+i),x,100*i)
                  : fullAttention(recorder(book,'attention'),x,positions);
    const moe=experts(recorder(book,'moe'+i),mix.u,100*i+50);
    layers.push({...mix,...moe});
    x=moe.y;
  }
  const log=recorder(book,'output');
  const final=norm(log,'最後一次 RMSNorm','83×4096',x);
  const last=log('只取末列','1×4096','前面的資訊已經透過記憶和注意力來到最後一列。',['H',final],'→',['h',[final.at(-1)]]);
  // Fixed readout for the lesson. The last two columns score 是 and 否.
  const head=cat(weights(4,9,512,.24),tr([[-1,-2,0,5],[-2,-1,0,-5]]));
  const logits=project(log,'LM Head','1×4096 · 4096×248320 → 1×248320',last,head);
  const probs=softmax(log,'整份詞表','1×248320',logits);
  const id=probs[0].indexOf(Math.max(...probs[0]));
  log('取機率最高的 ID','1×1','只走一步。把 ID 對回示範詞表就得到下一個 token。',['機率',probs],'→',['ID',[[id]]]);
  return {...encoded,layers,last,logits,probs,id};
}
