import {branches, dilations} from './model.js';

// A matrix view always exposes its full shape. The two visible axes are the
// last two axes. The singleton batch is retained and can be inspected as well.
const streams = Object.fromEntries(branches.map(s=>[s.id,s]));
const names=Object.keys(streams);
const first=[0,1], times=[47,48,49], five=[0,1,2,3,4];
const fusionRows=names.flatMap((_,i)=>[32*i,32*i+1]);
const windowRows=[0,1,128,129,256,257];
const prev = id=>id==='r1'?'fusion':'r'+(+id.slice(1)-1);

export function dependencies(id) {
  if (id==='input'||id==='split') return ['input'];
  if (streams[id]) return ['input',id];
  if (id==='merge') return names;
  if (id==='fusion') return [...names,id];
  if (id==='head') return ['r6',id];
  if (id==='scores') return ['head'];
  if (/^r[1-6]$/.test(id)) return [prev(id),id];
  return [];
}
export function decode(raw,variant) {
  return Object.fromEntries(Object.entries(raw).map(([key,obj])=>{
    const {shape}=obj;
    const flat = variant==='B' ? (obj.b??obj.v) : obj.v;
    const nz = variant==='B' ? (obj.nb??obj.nz) : obj.nz;
    const sparse = nz && new Map(nz);
    const cells=view(shape,(r,c)=>{
      const k=r*shape.at(-1)+c;
      return sparse ? sparse.get(k)??0 : flat[k];
    });
    return [key,cells];
  }));
}
export function operations(id) {
  if (streams[id]) return [['conv','逐點卷積'],['bn','BatchNorm'],['silu','SiLU']];
  if (/^r[1-6]$/.test(id)) return [
    ['bn1','第一次 BN'],['act1','第一次 SiLU'],['window','選出三個時間點'],['conv3','膨脹卷積'],
    ['bn2','第二次 BN'],['act2','第二次 SiLU'],['conv1','逐點卷積'],['add','加回原輸入']
  ];
  return ({
    input:[['align','同一時間拼成一列'],['center','求平均，移到零附近'],['scale','除以標準差'],['clip','限制極端值']],
    split:[['transpose','交換時間與通道'],...names.map(k=>[k,'取出'+streams[k].label])],
    merge:[['cat','沿通道軸串接']], fusion:[['conv','混合 160 個通道']],
    head:[['bn','輸出層 BN'],['silu','輸出層 SiLU'],['conv','投影成五個值'],['bias','各自加上偏置'],['transpose','把時間換回列']],
    scores:[['sigmoid','換成事件分數'],['peaks','挑局部高點'],['time','計算重播時間']]
  })[id]??[['intro','模型總圖']];
}

function view(shape,read) {
  return {shape, at:(...ij)=>read(ij.at(-2),ij.at(-1))};
}
function map(x,fn) {
  return view(x.shape,(r,c)=>fn(x.at(r,c),r,c));
}
function transpose(x) {
  return view([1,x.shape.at(-1),x.shape.at(-2)],(i,j)=>x.at(j,i));
}
function part(x,stream) {
  const {start,width:n}=streams[stream];
  return view([1,n,96],(i,j)=>x.at(j,start+i));
}
function join(raw) {
  return view([1,160,96],(i,j)=>raw[names[Math.floor(i/32)]].out.at(i%32,j));
}
function windowed(x,d) {
  return view([1,384,96],(i,j)=>{
    const t=j+d*(Math.floor(i/128)-1);
    return t<0||t>=96 ? 0 : x.at(i%128,t);
  });
}
const M=(name,tensor,rows=first,cols=times)=>({name,tensor,rows,cols});
const step=(note,...lines)=>({note,lines});
const product=(note,w,x,z,keys,rows=first)=>step(note,
  [M('W',w,rows,keys),'⋅',M('X',x,keys),'＝',M('Y',z,rows)]);

function align({raw,action2,motion8,audio8}) {
  const aligned=({label,start,width,keys})=>M(label,view([1,96,width],(i,j)=>raw.at(i,start+j)),times,keys);
  const all=branches.flatMap(s=>[aligned(s),'∥']).slice(0,-1);
  const selected=branches.flatMap(s=>s.keys.map(j=>s.start+j));
  return step('原始動作矩陣每兩個格點才換一筆，除以 2 後取整數。鏡頭和聲音每兩筆取一筆，索引乘 2。球場與場景已是 4 Hz。時間對上後，才能把同一刻的五份紀錄橫著接在一起。',
    [M('動作 2 Hz',action2,[23,24,25],first),'⌊i ÷ 2⌋ →',aligned(streams.action)],
    [M('鏡頭 8 Hz',motion8,[94,95,96,97,98],streams.motion.keys),'2i →',aligned(streams.motion)],
    [M('聲音 8 Hz',audio8,[94,95,96,97,98],first),'2i →',aligned(streams.audio)],
    [...all,'＝',M('X',raw,times,selected)]);
}
function input(op,data) {
  if(op==='align') return align(data);
  const {raw,mean,std,x}=data;
  const cols=[10,24,31];
  const a=M('X',raw,times,cols);
  const mu=M('μ',mean,[0],cols);
  const centered=map(raw,(v,i,j)=>v-mean.at(0,j));
  const c=M('X − μ',centered,times,cols);
  const denom=map(std,v=>Math.max(.0001,v));
  const norm=M('Z',map(centered,(v,i,j)=>v/denom.at(0,j)),times,cols);
  if(op==='center') return step('每欄把 96 格相加除以 96 得到 μ，減法時把同一列平均值套到每一格。切換 A、B 比較第 31 欄，兩段影片的平均也會不同。',
    ['Σ 時間軸',a,'÷ 96 ＝',mu],[a,'−',mu,'＝',c]);
  if(op==='scale') return step('把每格與平均的差平方，沿時間取平均後開根號。固定不動的欄位，像第 17 欄球門位置，標準差會是 0，所以分母至少取 0.0001。',
    ['√(Σ',c,'² ÷ 96) ＝',M('σ',std,[0],cols)],
    ['max(σ, 0.0001) ＝',M('分母',denom,[0],cols)],
    [c,'÷',M('分母',denom,[0],cols),'＝',norm]);
  return step('大於 6 改成 6，小於 −6 改成 −6，中間照抄。即使有一格偵測跳得很遠，也能限制它影響後面計算的幅度。',
    [norm,'限制在 [−6, 6] →',M('X 標準化',x,times,cols)]);
}
function split(op,x) {
  const t=transpose(x);
  if(op==='transpose') return step('第 48 列第 31 欄，現在在第 31 列第 48 欄。批次只有一段，最前面的 1 留著。',
    [M('X',x,times,[10,24,31]),'轉置 →',M('Xᵀ',t,[10,24,31])]);
  const {label,start,width:n,keys}=streams[op];
  return step('取出通道 '+start+' 到 '+(start+n-1)+'，一共 '+n+' 列。右邊改從 0 編號，時間欄不動。',
    [M('Xᵀ',t,keys.map(i=>i+start)),'切片 →',M(label,part(x,op),keys)]);
}
function bn(x,data,key) {
  const stat=tag=>data[key+tag];
  const vector=(tag,label)=>M(label,stat(tag),first,[0]);
  const centered=map(x,(v,r)=>v-stat('Mean').at(r,0));
  const scale=map(stat('Var'),v=>Math.sqrt(v+.00001));
  const norm=map(centered,(v,r)=>v/scale.at(r,0));
  const scaled=map(norm,(v,r)=>v*stat('Gamma').at(r,0));
  return step('這次用模型保存的各通道平均 μ 和變異數 v。推論時不再用這段影片重算它們。每列重複使用同一個縮放量 γ 與平移量 β。',
    [M('輸入',x),'−',vector('Mean','μ'),'＝',M('差',centered)],
    ['√(',vector('Var','v'),'+ 0.00001 ) ＝',M('分母',scale,first,[0])],
    [M('差',centered),'÷',M('分母',scale,first,[0]),'＝',M('N',norm)],
    [vector('Gamma','γ'),'⊙',M('N',norm),'＝',M('γN',scaled)],
    [M('γN',scaled),'＋',vector('Beta','β'),'＝',M('BN',data[key])]);
}
function silu(x,out,drop=false) {
  const gate=M('σ(X)',map(x,v=>1/(1+Math.exp(-v))));
  return step('先將每格換成 0 到 1 的門值，再把原值逐格乘上它。負值會縮小，強的正訊號大多保留下來。'+(drop?'接著的 Dropout1d 在推論時不會關掉任何通道。':''),
    ['1 ÷ (1 ＋ exp(−',M('X',x),')) ＝',gate],
    [M('X',x),'⊙',gate,'＝',M('SiLU',out)]);
}
function residual(id,op,data) {
  const x=data[prev(id)].out, r=data[id], d=dilations[+id.slice(1)-1];
  switch(op){
    case 'bn1': return bn(x,r,op);
    case 'act1': return silu(r.bn1,r.act1);
    case 'window': return step('以第 48 格為中心，拿第 '+(48-d)+'、48、'+(48+d)+' 格。每格取出全部 128 個通道，直著疊成 384 個值。取樣超出短片時補 0。每個時間點都做一次。',
      [M('SiLU ①',r.act1,first,[48-d,48,48+d]),'依時間疊成一欄 →',M('取樣窗',windowed(r.act1,d),windowRows,[48])]);
    case 'conv3': return product('把卷積核 [128,128,3] 按照左、中、右排成 [128,384]，跟取樣窗的列順序對齊。每一組權重都能同時讀三個時刻，這裡沒有偏置。',
      r.w3,windowed(r.act1,d),r.conv3,windowRows);
    case 'bn2': return bn(r.conv3,r,op);
    case 'act2': return silu(r.bn2,r.act2,true);
    case 'conv1': return product('前一步已看過左、右的時間點。現在只在同一刻混合通道，算出要補回主路的量。卷積核寬度為 1，沒有偏置。',r.w1,r.act2,r.conv1,first);
    case 'add': return step('把同一列、同一欄加起來，讓原來的線索繼續往下走。右邊的矩陣就是下一層收到的輸入。',
      [M('原輸入',x),'＋',M('補上的量',r.conv1),'＝',M('R'+id.slice(1),r.out)]);
  }
}

function output(op,{head:h,r6}) {
  if(op==='bn') return bn(r6.out,h,'bn');
  if(op==='silu') return silu(h.bn,h.act);
  if(op==='conv') return product('這次卷積核為 [5,128,1]。把最後一軸的 1 收起來，五列權重各自讀一遍所有通道，先把偏置留到下一步。',h.w,h.act,h.conv,first,five);
  const z=transpose(h.z);
  if(op==='bias') return step('五種輸出的基準各不相同。第 0 列每一格加上射門偏置，第 1 列每一格加上時間偏置，其餘依序套用。',
    [M('投影',h.conv,five),'＋',M('b',h.bias,five,[0]),'＝',M('Z',z,five)]);
  return step('原本第 48 欄的五個值，現在改放在第 48 列。下一步對第 0、2、3、4 欄算 Sigmoid，保留第 1 欄的正負號。',
    [M('Z',z,five),'轉置 →',M('輸出',h.z,times,five)]);
}
export function scores({head}) {
  return Array.from({length:96},(_,i)=>five.map(j=>head.scores.at(i,j)));
}
function classify(op,h,correct) {
  if(op==='sigmoid') {
    const logits=[0,2,3,4];
    const columns=[0,1,2,3];
    const cls=tensor=>view([1,96,4],(r,c)=>tensor.at(r,logits[c]));
    const offset=view([1,96,1],i=>h.z.at(i,1));
    return step('抽出原本的第 0、2、3、4 欄，依序是射門、回傳、撲救、角球。四欄各自套用 Sigmoid 後，才把時間偏移放回第 1 欄。輔助事件讓你比較，實際挑峰只用射門分數。',
      ['1 ÷ (1 ＋ exp(−',M('四欄原值',cls(h.z),times,columns),')) ＝',M('四欄分數',cls(h.scores),times,columns)],
      ['插回',M('時間偏移',offset,times,[0]),'→',M('五欄合併',h.scores,times,five)]);
  }
  if(op==='peaks') {
    const shot=view([96,1],i=>h.scores.at(i,0));
    const neighborhood=view([96,3],(i,j)=>i+j-1<0||i+j-1>95?-1:h.scores.at(i+j-1,0));
    return step('先跟左右相鄰的分數比高低，頭尾缺的一邊當成 −1。連續同高取中點。先保留較高峰，把距離小於最小間隔的次峰劃掉，再檢查是否達到門檻。上圖的表格會跟著設定重算。',
      [M('射門分數',shot,[47,48,49,51,52,53],[0]),'左右各取一格 →',
        M('左、中、右',neighborhood,[48,49,52],[0,1,2])]);
  }
  const indices=view([96,1],i=>i);
  const at=map(indices,i=>i/4);
  const prediction=view([96,1],i=>h.z.at(i,1));
  const offset=map(prediction,v=>correct?Math.max(-.75,Math.min(.75,v)):0);
  const sum=map(at,(v,i)=>v+offset.at(i,0));
  const rows=[48,52];
  return step('先用格號除以 4 換成秒。'+(correct?'把預測偏移限制在 ±0.75 秒內，再加回格點時間。':'已關閉修正，這次加上 0 秒。')+'最後限制在第 0 到 23.75 秒。下表列出試算時間，只有上方通過篩選的點會送去剪片。',
    [M('格號',indices,rows,[0]),'÷ 4 ＝',M('原始秒數',at,rows,[0])],
    [M('預測偏移',prediction,rows,[0]),correct?'限制在 [−0.75, 0.75] →':'不採用 →',M('採用偏移',offset,rows,[0])],
    [M('原始秒數',at,rows,[0]),'＋',M('採用偏移',offset,rows,[0]),'＝',M('修正後',sum,rows,[0])],
    ['限制到影片範圍 →',M('秒',map(sum,v=>Math.min(23.75,Math.max(0,v))),rows,[0])]);
}
export function lesson(id,op,data,correct=true) {
  if(id==='input') return input(op,data.input);
  if(id==='split') return split(op,data.input.x);
  if(streams[id]) {
    const s=data[id];
    if(op==='bn') return bn(s.conv,s,'bn');
    if(op==='silu') return silu(s.bn,s.out);
    return product('推論時 Dropout 原樣通過。將卷積核最後一軸的 1 收起來，直接左乘輸入矩陣。每個時間點都用這組權重。示範省略的輸入通道權重全為 0，沒有偏置。',
      s.w,part(data.input.x,id),s.conv,streams[id].keys);
  }
  if(id==='merge') return step('每路各占 32 列。每隔 32 列就能看到下一路的頭兩個值，第 128 列開始就是聲音。',
    names.flatMap(k=>[M(streams[k].label,data[k].out),'∥']).slice(0,-1).concat(['＝',M('串接',join(data),fusionRows)]));
  if(id==='fusion') return product('五路各自前兩個通道都有貢獻。對照 W 的欄號和 X 的列號，前兩列各有十個非零權重，全部列出。這一層沒有偏置。',data.fusion.w,join(data),data.fusion.out,fusionRows);
  if(id==='head') return output(op,data);
  if(id==='scores') return classify(op,data.head,correct);
  return residual(id,op,data);
}
