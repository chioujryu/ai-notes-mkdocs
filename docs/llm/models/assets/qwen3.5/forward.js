import {attend, deltaNet, fullAttention} from '../../../../javascripts/lesson-attention.js';
import { seq, grid, tr, sum, map, add, mul, scale, cat, sub, productPreview, mm, sigmoid, silu, tanhGelu, gelu, weights, recorder, project, norm, softmax, rotate } from '../../../../javascripts/lesson-math.js';
export { productPreview };
// The browser and the tests use the same operations. No checkpoint is loaded.
// Every row in the notebook captures the operands *at the time of calculation*.
export const words = ['〈圖始〉','〈圖〉','〈圖終〉','這張','收據','已付款','嗎','？','答：','是','否'];
export const ids = [0,1,1,2,3,4,5,6,7,8];
export const officialIds = [248053,...Array(72).fill(248056),248054,138031,96150,99717,96221,100861,102897,10992,96517,4960];
export const officialPositions = officialIds.map((id,i)=>{
  if(id===248056) return [1,1+Math.floor((i-1)/12),1+(i-1)%12];
  return Array(3).fill(i===0?0:i-60);
});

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
  const att=attend(log,'看整張圖',qr,kr,v,false,288,72);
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
  const config={length:83,width:4096,values:8192,full:8192,kv:512,labels:ids.map(id=>words[id])};
  const layers=[];
  let x=encoded.fused;
  for (let i=1;i<=4;i++) {
    const mix=i<4 ? deltaNet(recorder(book,'gdn'+i),x,100*i,config)
                  : fullAttention(recorder(book,'attention'),x,positions,config);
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
