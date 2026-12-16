// A runnable reduced-width model. The actual checkpoints supply dimensions, never weights.
import {seq,grid,tr,map,add,mul,cat,sub,mm,sigmoid,silu,tanhGelu,gelu,weights,
  recorder,project,norm,softmax,rotate} from '../../javascripts/lesson-math.js';
import {attend,deltaNet,fullAttention} from '../../javascripts/lesson-attention.js';
import {inputs} from './inputs.js';

export const source=(model,branch='A')=>inputs[model==='4B'?'video':branch];
const product=(m,k,n)=>m+'×'+k+' · '+k+'×'+n+' → '+m+'×'+n;
const specs={
  '4B':{depth:24,dim:1024,inner:4096,width:2560,ffn:9216,rows:10800,seed:0},
  '9B':{depth:27,dim:1152,inner:4304,width:4096,ffn:12288,rows:1440,seed:8000}
};
// Dark cells represent ink on miniature cue cards. The two patches in time share one tube.
const cards=['10001000','10101010','10000000','11001100','00110011','10011001','01100110'];
const ends =['11001000','10111010','10100010','11011100','00111011','10011101','11100111'];
const facts=['自信','三盤','只給兩分','嫌奶油','翻牌','摘眼罩','再吃'];
function frames(clip,planner) {
  // Two 2×2 image crops (E04, E05) side by side, each repeated for its still-image tube.
  const still=ends[3].slice(1,3)+ends[4].slice(1,3)+ends[3].slice(5,7)+ends[4].slice(5,7);
  return (planner?[still,still]:[cards[clip],ends[clip]]).map(bits=>
    grid(2,4,(i,j)=>bits[4*i+j]==='1'?[60,32,16]:[255,240,208]));
}

function patchInput(book,config,clip,planner){
  const {rows:r,dim:d,seed}=config, rgb=frames(clip,planner);
  const log=recorder(book,'pixels');
  const channels=rgb.map((frame,t)=>seq(3,c=>{
    const x=map(frame,p=>p[c]), scaled=map(x,v=>v/255), centered=map(scaled,v=>v-.5);
    return log('第 '+(t+1)+' 幀 · '+'RGB'[c], '320×576','除以 255，減去平均值 0.5，再除以標準差 0.5。白色為正、深色為負。',
      ['像素',x],'÷',['上限',[[255]]],'=',['比例',scaled],'↵',
      ['比例',scaled],'−',['平均',[[.5]]],'=',['差',centered],'↵',
      ['差',centered],'÷',['標準差',[[.5]]],'=',['標準化',map(centered,v=>v/.5)]);
  }));
  const coords=seq(8,i=>[Math.floor(i%4/2),i%2+(planner?0:2*Math.floor(i/4))]);
  const patches=coords.map(([h,w],i)=>seq(3,c=>channels.map(x=>x[c][h][w+(planner?2*Math.floor(i/4):0)])).flat());
  log('依照合併順序攤開',r+'×1536','每四列為一組。每個通道先取前幀、再取後幀，依 R、G、B 接在一起。',['座標 h,w',coords],['P',patches]);
  const proj=recorder(book,'patch');
  const y=project(proj,'3D 卷積改寫成矩陣乘法',product(r,1536,d),patches,weights(6,4,seed+11,.55),weights(1,4,seed+12,.1));
  const corners=weights(4,4,seed+13,.4);
  const blend=coords.map(([i,j])=>{
    const u=j/(planner?1:3);
    return [(1-i)*(1-u),(1-i)*u,i*(1-u),i*u];
  });
  const pos=proj('插值取得位置向量','48×48×'+d+' → '+r+'×'+d,'教學位置表有四個角。高、寬分別縮到 0 至 1，用相鄰角點的比例加權。',
    ['比例',blend],'·',['四角',corners],'=',['位置',mm(blend,corners)]);
  const x=proj('加上位置',r+'×'+d,'左邊和右邊的筆畫可以有不同含義。',['投影',y],'+',['位置',pos],'=',['X',add(y,pos)]);
  return {rgb,patches,coords,x};
}

function visionBlock(x,coords,c,layer){
  const {rows:r,dim:d,inner:f}=c, seed=c.seed+50+10*layer;
  const book={}, log=recorder(book,'vit'), real=r+'×'+d;
  const n=norm(log,'視覺 LayerNorm 1',real,x,'ln');
  const qkv=project(log,'視覺 QKV',product(r,d,3*d),n,weights(4,12,seed,.39),weights(1,12,seed+1,.05));
  const q=rotate(log,'空間 RoPE · Q',r+'×'+d/16,sub(qkv,0,4),coords);
  const k=rotate(log,'空間 RoPE · K',r+'×'+d/16,sub(qkv,4,4),coords);
  const v=sub(qkv,8,4);
  log('分組前的 V',r+'×'+d/16,'小例子只用一頭。影片同一對幀可以互看，兩張獨立圖片分別運算。',['V',v]);
  const parts=c.rows===10800?1:2;
  const heads=seq(parts,i=>{
    const slice=a=>a.slice(i*8/parts,(i+1)*8/parts);
    return attend(log,'組 '+(i+1),slice(q),slice(k),slice(v),false,720,d/16);
  });
  const o=project(log,'合併視覺頭',product(r,d,d),heads.flatMap(a=>a.y),weights(4,4,seed+2,.28),weights(1,4,seed+3,.04));
  const u=residual(log,real,x,o);
  const b=norm(log,'視覺 LayerNorm 2',real,u,'ln');
  const up=project(log,'視覺 FFN 升維',product(r,d,f),b,weights(4,8,seed+4,.3),weights(1,8,seed+5,.04));
  const a=log('GELU 近似',r+'×'+f,'0.5x × (1 + tanh(√(2/π) × (x + 0.044715x³)))。',['x',up],'→',['GELU',map(up,tanhGelu)]);
  const down=project(log,'視覺 FFN 降維',product(r,f,d),a,weights(8,4,seed+6,.23),weights(1,4,seed+7,.04));
  return {lines:book.vit,y:residual(log,real,u,down)};
}
function residual(log,real,x,y){
  return log('殘差相加',real,'保留輸入線索，把本次修正加回去。',['原向量',x],'+',['修正',y],'=',['輸出',add(x,y)]);
}

function merge(log,x,c){
  const {rows:r,dim:d,width:w,seed}=c;
  const h=norm(log,'合併之前做 LayerNorm',r+'×'+d,x,'ln');
  const joined=log('鄰近四塊拼成一列',r+'×'+d+' → '+r/4+'×'+4*d,'先橫向再縱向，順序與切塊一致。',
    ['H',h],'→',['拼接',seq(2,i=>h.slice(4*i,4*i+4).flat())]);
  const y=project(log,'合併器的第一層',product(r/4,4*d,4*d),joined,weights(16,16,seed+24,.25),weights(1,16,seed+25,.08));
  const a=log('GELU',r/4+'×'+4*d,'x × Φ(x)，Φ 是標準常態的累積機率。',['Y',y],'→',['GELU',map(y,gelu)]);
  return project(log,'對齊語言模型寬度',product(r/4,4*d,w),a,weights(16,4,seed+26,.42),weights(1,4,seed+27,.08));
}

function languageInput(log,visual,c,planner,branch,clip){
  const words=planner?['事件表','E04','圖','E05','40秒','名牌','評語','E','0','4','5']:
    ['時間','起','影','終',...facts,'分數','2','8'];
  const ids=planner?[0,1,2,3,2,4,branch==='A'?5:6,7,8]:[0,1,2,2,3,4+clip,11];
  const positions=ids.map((_,i)=>!planner&&i===3?[2,2,3]:[i,i,i]);
  const table=weights(words.length,4,c.seed+31,.7);
  if(planner){
    table[5]=[1.8,-1.2,1.4,-1.3];
    table[6]=[-1.8,1.2,-1.4,1.3];
  } else {
    table[12]=[1,0,0,0];
    table[13]=[-1,0,0,0];
  }
  const lookup=grid(ids.length,words.length,(i,j)=>Number(ids[i]===j));
  log('小詞表查找',c.length+'×248320','每個 ID 指向一列，用 1 標出來。小詞表依序為 '+words.map((w,i)=>i+'＝'+w).join('、')+'。',['ID',[ids]],'→',['one-hot',lookup]);
  const e=log('取出詞向量',product(c.length,248320,c.width),'每一列代表序列的一個位置。',['one-hot',lookup],'·',['詞表',table],'=',['嵌入',mm(lookup,table)]);
  let j=0;
  const fused=log('替換視覺占位符',c.length+'×'+c.width,'按出現順序替換 ID 2 的兩列。',['原嵌入',e],['視覺',visual],'→',['X₀',e.map((row,i)=>ids[i]===2?visual[j++]:row)]);
  log('三軸位置','3×1×'+c.length,'每列按時間、高、寬排列。小影片的兩塊只差一欄，兩張獨立的圖則各佔一個位置。',['位置',positions]);
  return {words,ids,positions,table,fused};
}

function feedForward(log,u,c,seed) {
  const {length:l,width:d,ffn:f}=c, real=l+'×'+d;
  const n=norm(log,'FFN 的 RMSNorm',real,u);
  const g=project(log,'gate 投影',product(l,d,f),n,weights(4,8,seed,.37));
  const up=project(log,'up 投影',product(l,d,f),n,weights(4,8,seed+1,.38));
  const mixed=log('SwiGLU',l+'×'+f,'SiLU(g) = g ⊙ σ(g)，再逐項乘上 up。',['g',g],'⊙',['σ(g)',map(g,sigmoid)],'=',['SiLU',map(g,silu)],'↵',
    ['SiLU',map(g,silu)],'⊙',['up',up],'=',['混合',mul(map(g,silu),up)]);
  return residual(log,real,u,project(log,'down 投影',product(l,f,d),mixed,weights(8,4,seed+2,.32)));
}

export function forward(model,branch='A',clip=2){
  const planner=model==='9B', book={};
  const c={...specs[model],length:source(model,branch).ids.length,values:4096,full:4096,kv:1024};
  const {rgb,patches,coords,x}=patchInput(book,c,clip,planner);
  const vision=[], layers=[];
  let h=x;
  for(let i=1;i<=c.depth;i++){
    const v=visionBlock(h,coords,c,i);
    vision.push(v);
    h=v.y;
  }
  const visual=merge(recorder(book,'merge'),h,c);
  const lang=languageInput(recorder(book,'fusion'),visual,c,planner,branch,clip);
  c.labels=lang.ids.map(id=>lang.words[id]);
  h=lang.fused;
  for(let i=1;i<=32;i++){
    const pages={}, seed=c.seed+i*100+500;
    const mixer=i%4===0?fullAttention(recorder(pages,'gated'),h,lang.positions,c,seed)
      :deltaNet(recorder(pages,'delta'),h,seed,c,recorder(pages,'memory'));
    const y=feedForward(recorder(pages,'ffn'),mixer.u,c,seed+10);
    layers.push({x:h,...mixer,y,pages});
    h=y;
  }
  const log=recorder(book,'output');
  const final=norm(log,'最後一次 RMSNorm',c.length+'×'+c.width,h);
  const last=log('取最後一個輸入位置','1×'+c.width,'這一列已看過全部前文，還沒有放入答案。',['H',final],'→',['h',[final.at(-1)]]);
  // Hand-chosen opposite digit directions for the two lesson goals. Same weights for both.
  const head=planner?cat(weights(4,9,8422,.34),tr([[1,.35,0,-1],[-1,-.35,0,1]])):tr(lang.table);
  const logits=project(log,'LM Head',product(1,c.width,248320),last,head);
  const raw=softmax(log,'全部候選','1×248320',logits);
  const mask=[lang.words.map((_,i)=>i>=lang.words.length-2?0:-Infinity)];
  const allowed=log('只保留允許的數字','1×248320','教學限定最後兩個候選，其他位置加負無窮。',['logits',logits],'+',['M',mask],'=',['候選',add(logits,mask)]);
  const probs=softmax(log,'條件機率','1×248320',allowed);
  const index=probs[0].indexOf(Math.max(...probs[0]));
  log('選最大值','1×1','取最大機率所在的欄，再用小詞表查回字。',['機率',probs],'→',['ID',[[index]]]);
  return {book,vision,layers,rgb,patches,visual,...lang,last,head,logits,raw,probs,token:lang.words[index]};
}

export function features() {
  return seq(7,i=>forward('4B','A',i).last[0]);
}

// The PDF supplies these observations. Only the digit is decoded in this experiment.
export function verifiedPlan(score,branch){
  const evidence = {S31:'2','frame@197000':'2'};
  const fact='3 號只得 '+score+' 分';
  if (!Object.values(evidence).every(value=>value===score) ||
      !source('9B',branch).prompt.includes('E03 '+fact.replaceAll(' ',''))) {
    throw new Error('分數與 S31、畫面或事件表不一致，請先回查 E03。');
  }
  const record={clip:'E03',refs:Object.keys(evidence),fact:fact+'。',shop:null};
  return {record,...forward('9B',branch)};
}
