// All operands point at full tensors. Only the displayed rows and columns are projected.
import { unpack, windowView, range, dimensions, value, branches } from './tensors.js';

const names = {acc:'加速度',gyro:'角速度',audio:'聲音 MFCC',phone:'手機狀態'};
const bias = ['bias','加上偏置'];
const relu = ['relu','ReLU 保留正值'];
const fc = [['mul','線性投影'],bias];
const conv = [['window','排出滑動視窗'],['dw','Depthwise 分開讀時間'],['pw','Pointwise 混合通道'],bias,relu];
export function operations(id) {
  switch (id) {
    case 'story': return [['start','兩段散步']];
    case 'input': return Object.entries(names);
    case 'pool': return branches.map(b=>[b,names[b]+'的最大值']);
    case 'merge': return [['concat','拼接四路']];
    case 'head': return [...fc,['sigmoid','Sigmoid 逐項換成分數']];
    case 'scores': return [['compare','對照 51 個標籤']];
    case 'phone': case 'fc1': case 'fc2': return [...fc,relu];
    default: return conv;
  }
}

function operand(name, tensor, rows, cols) {
  const [,h,w] = dimensions(tensor);
  return {name,tensor,rows:rows ?? range(Math.min(3,h)),cols:cols ?? range(Math.min(4,w))};
}
function support(w, cols) {
  return range(w.shape[0]).filter(i=>cols.some(j=>w.at(i,j)!==0));
}
function product(x,w,y,cols) {
  const rows = support(w,cols);
  return [operand('X',x,null,rows),'·',operand('W',w,rows,cols),'=',operand('M',y,null,cols)];
}
const productNote = '下方只抽出選定輸出欄用得到的特徵。X 的欄號對應 W 的列號，跳過的權重都是 0。';

function convolution(source,layer,op) {
  const {k,d,w,m} = layer;
  const [width,channels] = k.shape;
  const windows = windowView(source,width);
  const [,count] = windows.shape;
  const offsets = support(k,[0]);
  if (op==='window') {
    const columns = [...new Set([0,1,2,width-1])];
    const samples = [...new Set([0,1,2,3,4,width-1,width+1])].sort((a,b)=>a-b);
    return {
      note:`視窗橫跨 ${width} 格，從第 0 格開始，每次右移 2 格。先看通道 0。第 0 列取 0～${width-1}，第 1 列取 2～${width+1}。每個通道都有一張這樣的表。`,
      line:[operand('X',source,samples,[0]),'展開為',operand('P',windows,[0,1],columns)]
    };
  }
  if (op==='dw') {
    return {
      note:`通道 0 用自己的核。P₀ [${count}×${width}] · K₀ [${width}×1] = D₀ [${count}×1]。這一欄只用到第 ${offsets.join('、')} 個位置，其餘係數全為 0。${channels} 個通道各算一次，先不混合。`,
      line:[
        {...operand('P',windows,null,offsets),slice:[count,width]},'·',
        {...operand('K',k,offsets,[0]),slice:[width,1]},'=',
        {...operand('D',d,null,[0]),slice:[count,1]}
      ]
    };
  }
  return {
    note:`把同一時間的 ${channels} 個通道排成一列，用同一組 W 投影到 ${w.shape[1]} 欄。這一步只沿通道相乘，時間長度維持 ${count}。${productNote}`,
    line:product(d,w,m,[0,1])
  };
}
function projection(layer, source, id, op) {
  const {w,m,bias,z,y} = layer;
  const cols = id==='head' ? [44,46] : [0,1];
  switch(op) {
    case 'mul': return {
      note:`每個輸出欄各有一套權重。${id==='head'?'第 44 欄是說話，第 46 欄是走路。':''}${productNote}`,
      line:product(source,w,m,cols)
    };
    case 'bias': return {
      note:'偏置 b 讓每個輸出有自己的起點。同一欄的每個時間點都加同一個值，這種對齊後相加的方式叫做廣播。',
      line:[operand('M',m,null,cols),'+',operand('b',bias,null,cols),'=',operand('Z',z,null,cols)]
    };
    case 'relu': return {
      note:'把每格和 0 比較，留下比較大的值。低於 0 的反應就停在這裡，正數原樣交給下一步。',
      line:['max(0,',operand('Z',z),') =',operand('Y',y)]
    };
    case 'sigmoid': return {
      note:'每格獨立算一次。先把分數取負號，再算指數、加 1，最後取倒數。每一欄都有自己的分母。',
      line:['1 ÷ (1 + exp(−',operand('Z',z,null,cols),')) =',operand('p',y,null,cols)]
    };
  }
}

export function work(id,op,raw,variant) {
  const data = Object.fromEntries(Object.entries(raw).map(([k,v])=>[k,unpack(v,variant)]));
  const layer = data[id];
  let source, result;
  if (id==='input') {
    source = layer[op];
    result = {
      note:{
        acc:'一列是一個時刻，三欄依序是 x、y、z 三軸加速度，單位為 m/s²。手機會感受到重力，靜止時讀值也可能不為 0。',
        gyro:'手機在口袋裡來回轉動，這三欄是繞 x、y、z 三軸的角速度，單位為 rad/s。正負號表示不同旋轉方向。',
        audio:'每列是短時間內聲音頻譜外形的 13 個係數。切換 A、B，觀察第 0 列，再回頭看看兩路動作訊號有沒有改變。',
        phone:'每一格是 0 或 1，表示某個狀態是否成立。早上八點同時落在 3～9 時和 6～12 時兩個區間，所以有兩格時段特徵為 1。'
      }[op],
      line:[operand(names[op],source,null,op==='phone'?range(34):undefined)]
    };
  } else if (id==='pool') {
    source = data[op+'2'].y;
    const max = layer[op].at(0,0);
    const peak = range(source.shape[1]).find(i=>source.at(0,i,0)===max);
    result = {
      note:`沿時間軸找每一欄自己的最大值。第 0 欄在位置 ${peak} 取到峰值，其他欄可以在不同時間達到峰值。下式只看第 0 欄。`,
      line:['maxₜ(',operand('Y',source,[...new Set([0,peak,source.shape[1]-1])],[0]),') =',operand('G',layer[op],[0],[0])]
    };
  } else if (id==='merge') {
    const parts = [...branches.map(b=>operand(names[b],data.pool[b],[0],[0,1])),operand('手機狀態',data.phone.y,[0],[0,1])];
    result = {
      note:'依序排入加速度、角速度、聲音、手機狀態。各取前兩欄核對，四段的起始欄號分別是 0、64、128、192。',
      line:['Concat(',...parts,') =',operand('X',layer.x,[0],[0,1,64,65,128,129,192,193])]
    };
  } else {
    const prev = {phone:()=>data.input.phone,fc1:()=>data.merge.x,fc2:()=>data.fc1.y,head:()=>data.fc2.y};
    if (prev[id]) source = prev[id]();
    else {
      const branch = id.slice(0,-1);
      source = id.endsWith('1') ? data.input[branch] : data[branch+'1'].y;
    }
    result = ['window','dw','pw'].includes(op)
      ? convolution(source,layer,op) : projection(layer,source,id,op);
  }
  return {...result,source,layer};
}

function indices(xs,size) {
  const list=[];
  xs.forEach((x,i)=>{
    if(x>(xs[i-1]??-1)+1) list.push(null);
    list.push(x);
  });
  if(xs.at(-1)<size-1) list.push(null);
  return list;
}
export function matrix({name,tensor,rows,cols,slice},fmt) {
  const [height,width] = slice || dimensions(tensor).slice(1);
  const columns = indices(cols,width);
  const body = indices(rows,height).map(i=>{
    if (i===null) return `<tr><td colspan="${columns.length}">⋮</td></tr>`;
    return '<tr>'+columns.map(j=>`<td>${j===null?'⋯':fmt(value(tensor,0,i,j))}</td>`).join('')+'</tr>';
  }).join('');
  const location = [
    tensor.shape.length===3 && (name==='P'?'通道 0':'批次 0'),
    height>1 && `列 ${rows.join(',')}`,
    `欄 ${cols.length===width?'全部':cols.join(',')}`
  ].filter(Boolean).join(' · ');
  const heading = slice ? name+'₀' : name;
  const full = slice ? `<small>完整 ${name} [${tensor.shape.join('×')}]</small>` : '';
  return `<div class="matrix" tabindex="0"><b>${heading} <span>[${(slice || tensor.shape).join('×')}]</span></b>
    <div class="values"><table aria-label="${name} 數值"><tbody>${body}</tbody></table></div>
    <small>${location}</small>${full}</div>`;
}
