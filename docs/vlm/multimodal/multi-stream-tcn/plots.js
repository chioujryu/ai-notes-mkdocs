// These are views of the same selected tensors as the equations. Labels live
// outside the SVG so they remain legible when a plot shrinks to phone width.
const range = (n, fn) => Array.from({length:n}, (_,i) => fn(i));
const trace = (tensor, c) => range(tensor.shape[1], t => tensor.at(0,t,c));
const fig = (title, body, note) => `<figure>
  <div class="plot-title">${title}</div>${body}<figcaption>${note}</figcaption></figure>`;
const svg = (label, w, h, content) =>
  `<svg role="img" aria-label="${label}" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">${content}</svg>`;
const axis = labels => `<div class="plot-axis">${labels.map(l=>`<span>${l}</span>`).join('')}</div>`;

// All lines in a single plot share the same vertical scale.
function curves(label, lines, peak) {
  const w = 640, h = 120, values = lines.flat();
  const lo = Math.min(...values), hi = Math.max(...values);
  const x = i => (i * w / (lines[0].length - 1)).toFixed(2);
  const y = v => hi===lo ? h/2 : (h-8 - (v-lo)/(hi-lo)*(h-16)).toFixed(2);
  const grid = range(5, i => `<path d="M${i*w/4} 0v${h}"/>`).join('');
  const zero = lo < 0 && hi > 0 ? `<path d="M0 ${y(0)}h${w}" stroke-dasharray="4 4"/>` : '';
  const paths = lines.map((series,j) => {
    const points = series.map((v,i)=>`${x(i)},${y(v)}`).join(' ');
    return `<polyline class="signal-${j}" points="${points}" vector-effect="non-scaling-stroke"/>`;
  }).join('');
  const marker = peak === undefined ? '' :
    `<path class="peak" d="M${x(peak)} 0v${h}"/><circle class="peak" cx="${x(peak)}" cy="${y(hi)}" r="6"/>`;
  return svg(label,w,h,`<g class="grid">${grid}${zero}</g>${paths}${marker}`);
}

function motion(signal, acc, fmt) {
  const unit = acc ? 'm/s²' : 'rad/s';
  const rows = ['X','Y','Z'].map((name,c)=>{
    const series = trace(signal,c);
    const span = `${fmt(Math.min(...series))} ～ ${fmt(Math.max(...series))}`;
    return `<div class="plot-lane">
      <div><b>${name} 軸</b><span>${span} ${unit}</span></div>
      ${curves(`${name} 軸的 20 秒波形，範圍 ${span} ${unit}`,[series])}
    </div>`;
  }).join('');
  return fig(`${acc?'加速度':'角速度'}的三個方向`,rows + axis(['0','5','10','15','20 秒']),
    `每秒取 40 筆，20 秒共 800 筆。三條線在同一時間對齊，各用自己的最小、最大值畫滿高度。${acc?'Y 軸還含有重力的影響。':'一個方向轉回來，角速度的正負也會跟著換。'}`);
}

// Finer spacing near zero keeps the quieter coefficients visible.
const stops = [-6,-3,-1,-0.5,-0.2,0,0.2,0.5,1,2,3];
const scale = ['#163c64','#2c6094','#5893be','#96bed8','#c9e2ef','#f6f8f9',
  '#f9e2bc','#f3bf7e','#e68d46','#bd501c','#802f12'];

function sound(source) {
  const [,frames,channels] = source.shape;
  // Combine cells into a single path per shade, rather than 5,460 DOM nodes.
  const paths = scale.map(() => []);
  for(let c=0;c<channels;c++) for(let t=0;t<frames;t++) {
    const value = source.at(0,t,c);
    const shade = stops.reduce((best,v,i)=>Math.abs(v-value)<Math.abs(stops[best]-value)?i:best,0);
    paths[shade].push(`M${t} ${c}h1v1h-1Z`);
  }
  const cells = paths.map((p,i)=>`<path fill="${scale[i]}" d="${p.join('')}"/>`).join('');
  const image = svg('MFCC 熱力圖，橫軸是時間，縱軸是係數編號',frames,channels,cells);
  const legend = scale.map((color,i)=>`<span><i style="background:${color}"></i>${stops[i]}</span>`).join('');
  return fig(`聲音的 ${channels} 個係數 × ${frames} 幀`,
    `<div class="plot-heat">
      <div><span>C0</span><span>C6</span><span>C12</span></div>
      ${image}${axis(['0','105','210','315','419 幀'])}
    </div><div class="plot-scale">${legend}</div>`,
    '為了讓時間從左往右讀，這張圖把輸入矩陣轉過來，每一欄是一幀。用最接近的刻度上色，越靠近 0 刻度越密。切換 A、B，留意最上面幾列的變化。');
}

// In the order of UCSD ExtraSensory's discrete: fields 183–208, 217–224.
const categories = [
  ['程式', '前景 暫停 背景 未回報'],
  ['充電來源', '插座 USB 無線 未回報'],
  ['電池', '未知 拔除電源 未充電 放電中 充電中 已滿 未回報'],
  ['電話', '未通話 通話中 未回報'],
  ['鈴聲', '一般 靜音 靜音震動 未回報'],
  ['網路', '無網路 Wi-Fi 行動網路 未回報'],
  ['時段', '00–06 03–09 06–12 09–15 12–18 15–21 18–24 21–03'],
];

function phone(source) {
  let column = 0;
  const rows = categories.map(([label,fields])=>{
    const first = column;
    const enabled = [];
    const bits = fields.split(' ').map(field=>{
      const i = column++, value = source.at(0,i);
      if(value) enabled.push(field);
      const info = `欄 ${i}，${field}，值 ${value}`;
      return `<span data-bit="${value}" title="${info}" aria-label="${info}">${value}</span>`;
    }).join('');
    return `<div class="plot-feature"><b>${label}</b><div>${first}–${column-1}</div>
      <div class="plot-bits">${bits}</div><span>${enabled.join('、') || '無'}</span></div>`;
  }).join('');
  return fig('手機狀態的 34 個開關',rows,
    '欄號從 0 開始。深色的 1 代表符合這個狀態。早上 8 點同時落在 03–09 與 06–12 兩個區間，所以有兩格時段亮起。');
}

function windows(source,k,fmt) {
  const width = k.shape[0], count = width+4;
  const samples = range(count,i=>source.at(0,i,0));
  const lo = Math.min(...samples), hi = Math.max(...samples);
  const rows = range(3,i=>{
    const start = 2*i, span = `${start}–${start+width-1}`;
    const cells = range(width,j=>{
      const fraction = (samples[start+j]-lo)/(hi-lo || 1);
      return `<rect x="${start+j+0.06}" width=".88" height="1" fill-opacity="${0.14+fraction*0.86}"/>`;
    }).join('');
    const strip = svg(`第 ${i} 個視窗，位置 ${span}`,count,1,cells);
    return `<div class="plot-window"><b>列 ${i}</b>${strip}<span>${span}</span></div>`;
  }).join('');
  return fig(`通道 0 的前 3 個視窗，每個取 ${width} 筆`,rows,
    `每格是一筆輸入，從最淺的 ${fmt(lo)} 到最深的 ${fmt(hi)}。沿著同一欄往下看，重疊的位置讀到相同的數字。下一個視窗往右移 2 格。`);
}

function depthwise(source,{k,d},fmt) {
  const width = k.shape[0];
  const taps = range(width,i=>i).filter(i=>k.at(i,0)!==0);
  const rows = taps.map(i=>
    `<div><span>${i}</span><span>${fmt(source.at(0,i,0))}</span><span>${fmt(k.at(i,0))}</span></div>`
  ).join('');
  const strip = svg(`通道 0 的卷積核，第 ${taps.join('、')} 格權重非零`,width,1,
    range(width,i=>`<rect x="${i+0.06}" width=".88" height="1" fill="${taps.includes(i)?'#b74b16':'#d3e1ea'}"/>`).join(''));
  return fig('只在通道 0 裡看時間',
    `<div class="plot-taps">${strip}
      <div><b>位置</b><b>第一個視窗</b><b>核權重</b></div>${rows}</div>
      <div class="plot-value">D[0, 0, 0] = ${fmt(d.at(0,0,0))}</div>`,
    `上面 ${width} 格對應卷積核的 ${width} 個位置。橘色格子的權重列在圖下，其餘都是 0。每個通道各自做一次，彼此還沒交換資訊。`);
}

function pointwise({w,d,m},fmt) {
  const inputs = range(w.shape[0],i=>i).filter(i=>w.at(i,0)!==0);
  const rows = inputs.map(i=>
    `<div><span>通道 ${i}</span><span>${fmt(d.at(0,0,i))}</span><span>${fmt(w.at(i,0))}</span></div>`
  ).join('');
  const arrows = svg('加權後合成一個輸出',100,10,
    inputs.map((_,i)=>`<path d="M${100*(i+0.5)/inputs.length} 0v3L50 7v2" vector-effect="non-scaling-stroke"/>`).join('')+
    '<path class="tip" d="M48 7h4l-2 3Z"/>');
  return fig('固定在 t = 0，換成沿著通道看',
    `<div class="plot-taps"><div><b>來源</b><b>通道值</b><b>投影權重</b></div>${rows}</div>
     <div class="plot-mix">${arrows}</div><div class="plot-value">M[0, 0, 0] = ${fmt(m.at(0,0,0))}</div>`,
    `${w.shape[0]} 個輸入通道裡，只有這 ${inputs.length} 個連到輸出通道 0。每個輸出通道都用自己的一欄權重，這層一共合成 ${w.shape[1]} 個通道。`);
}

function activation({m,bias,z,y},relu,fmt) {
  const before = trace(relu ? z : m,0);
  const after = trace(relu ? y : z,0);
  const n = before.length, negatives = before.filter(v=>v<0).length;
  const effect = relu ? (negatives ? `有 ${negatives} 個負值被改成 0，其他值照原樣保留。` : '這一欄沒有負值，兩條線重疊。') :
    `每一格都加上同一個偏置 ${fmt(bias.at(0))}，所以整條曲線一起${bias.at(0)<0?'下':'上'}移。`;
  const t = relu && negatives ? before.findIndex(v=>v<0) : 0;
  const title = relu?'通道 0 經過 ReLU 前後':'通道 0 加上偏置前後';
  const legend = `<div class="plot-key"><span>${relu?'輸入 Z':'乘積 M'}</span><span>${relu?'輸出 Y':'加偏置後 Z'}</span></div>`;
  return fig(title,legend+curves(title,[before,after])+axis(['t = 0',`t = ${n-1}`]),
    `${effect} 在 t = ${t}，數值從 ${fmt(before[t])} 變成 ${fmt(after[t])}。`);
}

function maximum(source,branch,result,fmt) {
  const values = trace(source,0);
  const max = result.at(0,0), peak = values.indexOf(max);
  // Two stride-two filters give one final step per four original positions.
  const start = 4*peak;
  const width = branch==='audio' ? 8+2*(6-1) : 64+2*(32-1);
  const label = `通道 0 的最大值 ${fmt(max)}，最早出現在 t = ${peak}`;
  return fig(label,curves(label,[values],peak)+axis(['t = 0',`t = ${values.length-1}`]),
    `橘線標出峰值的位置。兩層卷積都每次走 2 格，回推到原始${branch==='audio'?'聲音幀':'取樣點'}，這一格能看到編號 ${start}–${start+width-1}。池化只留下分數，位置留在圖上方便你查。`);
}

export function plot(id,op,source,layer,fmt) {
  if(id==='input') {
    if(op==='phone') return phone(source);
    if(op==='audio') return sound(source);
    return motion(source,op==='acc',fmt);
  }
  if(id==='pool') return maximum(source,op,layer[op],fmt);
  if(op==='window') return windows(source,layer.k,fmt);
  if(op==='dw') return depthwise(source,layer,fmt);
  if(op==='pw') return pointwise(layer,fmt);
  if(op==='bias'||op==='relu') return activation(layer,op==='relu',fmt);
}
