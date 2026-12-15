import { receipt, forward, words, officialIds, officialPositions, productPreview } from './forward.js';
import { figure } from './figures.js';

const $ = id=>document.getElementById(id);
const steps=Array.from(document.querySelectorAll('main section'));
const media=matchMedia('(max-width: 900px)');
const switches=document.querySelectorAll('[data-case]');
let trial='A', digits=4, current=-1, showOverview=false;
const cases={A:forward(receipt(true)),B:forward(receipt(false))};
function fmt(v) {
  if(v===-Infinity)return '−∞';
  if(Number.isInteger(v))return String(v);
  return Math.abs(v)<10**(1-digits)?v.toExponential(2):v.toFixed(digits);
}
const pct=v=>(100*v).toFixed(2)+'%';
const size=x=>x.length+'×'+x[0].length;
const names={model:'圖 1　模型總圖',vision:'圖 2　視覺編碼',mixers:'圖 3　記憶與回看',moe:'圖 4　專家分工'};

function showDiagram() {
  const step=steps[current], key=step.id;
  const name=showOverview?'model':step.dataset.fig||'model';
  $('diagram').innerHTML=figure(name,key);
  $('caption').textContent=names[name];
  $('overview').hidden=!step.dataset.fig;
  $('overview').textContent=showOverview?'看細節':'看總圖';
  const stages=['圖像','合流','層 1','層 2','層 3','層 4','輸出'];
  const group=current<5?0:current<7?1:Math.min(6,2+Math.floor((current-7)/2));
  $('now').innerHTML=stages.map((s,i)=>'<span'+(i===group?' aria-current="step"':'')+'>'+s+'</span>').join('<i>→</i>');
}
function selectStep(i) {
  if(i===current) return;
  current=i;
  $('jump').selectedIndex=i;
  $('back').disabled=i===0;
  $('next').disabled=i===steps.length-1;
  $('progress').style.transform='scaleX('+(i+1)/steps.length+')';
  showDiagram();
}
function follow() {
  const line=media.matches?183:124;
  const i=steps.findLastIndex(s=>s.getBoundingClientRect().top<=line);
  selectStep(Math.max(i,0));
}
function toggleDiagram(on) {
  $('reveal').setAttribute('aria-expanded',String(on));
  $('reveal').textContent=on?'收圖':'看圖';
  $('drawing').classList.toggle('open',on);
}
function jump(i) {
  if(!steps[i])return;
  toggleDiagram(false);
  location.hash=steps[i].id;
  steps[i].scrollIntoView({block:'start'});
  selectStep(i);
}
$('jump').innerHTML=steps.map((s,i)=>`<option value="${i}">${i===0?'開場':String(i).padStart(2,'0')}　${s.dataset.name}</option>`).join('');
$('jump').onchange=e=>jump(+e.target.value);
$('next').onclick=()=>jump(current+1);
$('back').onclick=()=>jump(current-1);
$('reveal').onclick=()=>toggleDiagram(!$('drawing').classList.contains('open'));
$('overview').onclick=()=>{showOverview=!showOverview;showDiagram();};
$('diagram').onclick=e=>{
  const link=e.target.closest('[data-target]');
  if(!link)return;
  e.preventDefault();
  jump(steps.findIndex(s=>s.id===link.dataset.target));
};
document.addEventListener('keydown',e=>{if(e.key==='Escape')toggleDiagram(false);});
window.addEventListener('scroll',follow,{passive:true});
window.addEventListener('resize',follow);

// Numeric expressions are kept as separate, labelled matrices. The containing
// expression wraps between operands, never between columns of a matrix.
let printing=false;
function matrix(label,x,shape=size(x)) {
  if(printing && x[0].length>10) {
    const parts=[];
    for(let start=0;start<x[0].length;start+=10) {
      const end=Math.min(start+10,x[0].length);
      parts.push(matrix(label+' · 第 '+(start+1)+'–'+end+' 欄',x.map(row=>row.slice(start,end)),shape));
    }
    return parts.join('');
  }
  const cells=x.map(row=>row.map(v=>typeof v==='string'?v:fmt(v)));
  const width=Math.max(2,...cells.flat().map(s=>s.length));
  const body=cells.map(row=>row.map(s=>s.padStart(width)).join('  ')).join('\n');
  return `<span class="operand"><b>${label} <small>[${shape}]</small></b><span class="bracket">${body}</span></span>`;
}
function expression(...items) {
  return '<div class="expr">'+items.map(item=>Array.isArray(item)?matrix(...item):item==='↵'?'</div><div class="expr">':'<i>'+item+'</i>').join('')+'</div>';
}
function broad(label,x,rows,cols) {
  return matrix(label,rows.map(i=>cols.map(j=>i===null?j===null?'⋱':'⋮':j===null?'…':x[i][j])),size(x));
}
const inline=(title,inside)=>`<figure class="numerical"><figcaption>${title}</figcaption>${inside}</figure>`;
function table(header,rows) {
  return '<div class="scroll"><table><thead><tr>'+header.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+
  rows.map(r=>'<tr>'+r.map(t=>'<td>'+t+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
}

function heat(x,labels,title,prob=true) {
  const maximum=prob?1:Math.max(1e-12,...x.flat().map(Math.abs));
  const tiles=x.map((r,i)=>'<tr><th>'+labels[i]+'</th>'+r.map((v,j)=>{
    const intensity=Math.sqrt(Math.abs(v)/maximum);
    const bg=v>=0?'15,100,103':'161,69,25';
    const color=intensity>.63?'white':'#102535';
    return `<td style="background:rgba(${bg},${intensity});color:${color}" title="${labels[i]} → ${labels[j]}　${fmt(v)}">${prob?(100*v).toFixed(0):v.toFixed(2)}</td>`;
  }).join('')+'</tr>').join('');
  return inline(title,`<div class="scroll"><table class="heat"><thead><tr><th>${size(x)}</th>${labels.map(s=>'<th>'+s+'</th>').join('')}</tr></thead><tbody>${tiles}</tbody></table></div>`);
}

function drawPixels(image,large) {
  const rects=image.flatMap((r,i)=>r.map((rgb,j)=>`<rect x="${24*j}" y="${24*i}" width="24" height="24" fill="rgb(${rgb})" stroke="${large?'#dce6e6':'none'}" stroke-width="0.6"/>`)).join('');
  return `<svg viewBox="0 0 192 96" role="img" aria-label="左格已付款、右格未付款，勾在${trial==='A'?'左':'右'}格">${rects}
    ${large?'<path d="M48 0v96M144 0v96M0 48h192" stroke="#6a8495" stroke-width="1" stroke-dasharray="4 2"/>':''}
    <path d="M96 0v96" stroke="#16364a" stroke-width="1.6"/></svg>`;
}

function realPatchPreview(image) {
  // Every cell occupies 48 x 48 pixels, exactly three 16 x 16 official patches per axis.
  // Order is (merge row, merge column, within-group row, within-group column).
  const rows=Array.from({length:288},(_,idx)=>{
    const h=2*Math.floor(idx/48)+Math.floor(idx%4/2), w=2*Math.floor(idx/4%12)+idx%2;
    const rgb=image[Math.floor(h/3)][Math.floor(w/3)];
    return rgb.flatMap(v=>Array(512).fill(2*v/255-1));
  });
  const dark=rows.findIndex(r=>r[0]<0);
  return inline('原尺寸 · 第 '+(dark+1)+' 列是第一塊墨水。每個顏色各佔 512 欄，這裡各取兩欄。',
    '<div class="expr">'+broad('P',rows,[0,null,dark,null,287],[0,1,null,512,513,null,1534,1535])+'</div>');
}

function routing(layer) {
  const row=layer.routes.at(-1);
  return inline('手算 · 末列「答：」的分工',row.map((v,i)=>bar('專家 '+i,v)).join('')+
    '<p>共享專家的開關 = <b>'+fmt(layer.gate.at(-1)[0])+'</b>，獨立計算。</p>');
}
function bar(label,value) {
  return `<div class="bar"><span>${label}</span><span class="track"><span style="width:${value*100}%"></span></span><strong>${pct(value)}</strong></div>`;
}

function renderExamples() {
  const r=cases[trial], image=receipt(trial==='A'), {layers,book}=r;
  $('caseTitle').textContent='收據 '+trial+'　'+(trial==='A'?'左邊打勾':'右邊打勾');
  $('mark').innerHTML=drawPixels(image,false);
  $('pixelView').innerHTML=inline('手算 · 4×8 像素。虛線切圖塊，實線分左右兩格。','<div class="pixels">'+drawPixels(image,true)+'</div><div class="expr">'+[0,1,2].map(c=>matrix('RGB'[c],image.map(row=>row.map(rgb=>rgb[c])))).join('')+'</div>');
  $('bigPatches').innerHTML=realPatchPreview(image);
  $('projection').innerHTML=inline('原尺寸練習 · 先只看乘法。兩個 1536 抵消，留下 288 列、1152 欄。',
    expression(...productPreview(book.patch[0]))+
    '<p>這裡只示範尺寸，A 和 B 按上面說的重複和平分，跟上一節的實際像素節選分開看。想自己算一遍，就展開本節第一步，看小矩陣裡的每個數。</p>');
  $('visionMap').innerHTML=heat(r.visionAttention,['左1','左2','左3','左4','右1','右2','右3','右4'],'手算 · 每一列在看哪一塊？數字是百分比，色深代表比重大。');
  $('mergeView').innerHTML=inline('手算 · 合併後的兩格',expression(['視覺 token',r.visual]));
  $('vocab').innerHTML=table(['數字',...words.map((_,i)=>i)], [['詞',...words]]);
  const sample=[0,1,2,null,72,73,null,82];
  const positions=[0,1,2].map(c=>officialPositions.map(pos=>pos[c]));
  $('fusionView').innerHTML=inline('原模型 · 兩張表選同樣的欄，看圖塊位置怎麼變。',
    '<div class="expr">'+broad('IDs',[officialIds],[0],sample)+broad('時間、高、寬',positions,[0,1,2],sample)+'</div>')+
    inline('手算 · 對照第 2、3 列和剛剛的兩格',expression(['X₀',r.fused],['位置',r.positions]));
  const s=layers[0].states[0];
  const update=book.gdn1.find(row=>row.title.startsWith('頭 1 · 第 3 列')).items;
  const correction=update.find(item=>item[0]==='δ')[1][0][1];
  $('workedDelta').innerHTML=inline('手算 · 現在讀到右格。第一頭會怎麼改之前記下的值？',
    expression(...update)+'<p>看 δ 的第二個數，現在是 <b>'+fmt(correction)+'</b>。'+
    (correction>0?'舊預測偏低，要往上補。':'舊預測偏高，要往下修。')+
    '切換收據再看一次，連正負號都會改變。</p>');
  $('memory').innerHTML=inline('手算 · 第一頭，讀到左格和右格時的記憶',expression(['圖始之後',s[0]],'→',['左格之後',s[1]],'→',['右格之後',s[2]]))+
    heat(s.at(-1),['1','2'],'手算 · 讀完十列後的記憶。橫列是 K 的兩個特徵，直欄是 V 的兩個特徵。顏色越深，數值離零越遠。',false);
  layers.forEach((l,i)=>{$('router'+(i+1)).innerHTML=routing(l);});
  $('second').innerHTML=inline('手算 · 第三列的兩個頭',expression(['第一層 α',[layers[0].alpha[2]]],['第二層 α',[layers[1].alpha[2]]],['第二層 β',[layers[1].beta[2]]]));
  $('third').innerHTML=inline('手算 · U₃ 末列，換圖前後',expression(...['A','B'].map(t=>[t,[cases[t].layers[2].u.at(-1)]])));
  const labels=['始','左','右','終','這張','收據','已付','嗎','？','答'];
  const mask=officialIds.map((_,i)=>officialIds.map((_,j)=>j>i?-Infinity:0));
  $('fullMap').innerHTML=inline('原模型 · 第 1、2、82、83 列與同樣四欄。第 1 列只能看見自己。','<div class="expr">'+broad('因果遮罩 M',mask,[0,1,null,81,82],[0,1,null,81,82])+'</div>')+
    heat(layers[3].attention[0],labels,'手算 · 第一個查詢頭的注意力（%）。看右上角，再看最後一列。')+
    '<p>末列看左格的比例是 <b>'+pct(layers[3].attention[0][9][1])+'</b>，看右格是 <b>'+pct(layers[3].attention[0][9][2])+'</b>。圖上的百分比取整數，展開可看完整數值。</p>';
  const head=book.output.find(line=>line.title==='LM Head').items[2][1];
  $('result').innerHTML=inline('手算 · 先看兩個答案的分數，再看完整機率',
    expression(['h',r.last],'·',['W 的末兩欄',head.map(a=>a.slice(-2))],'=',['是、否',[r.logits[0].slice(-2)]])+
    bar('是',r.probs[0][9])+bar('否',r.probs[0][10])+'<p>收據 '+trial+' 的最高分 ID 是 <b>'+r.id+'</b>，對應「<b>'+words[r.id]+'</b>」。</p>');
  $('comparison').innerHTML=table(['手算結果','A　左邊勾選','B　右邊勾選'],[
    ['左格第一欄',...Object.values(cases).map(t=>fmt(t.visual[0][0]))],
    ...layers.map((_,i)=>['第 '+(i+1)+' 層末列第 4 欄',...Object.values(cases).map(t=>fmt(t.layers[i].y.at(-1)[3]))]),
    ...[9,10].map(id=>['P('+words[id]+')',...Object.values(cases).map(t=>pct(t.probs[0][id]))]),
    ['取最高分',...Object.values(cases).map(t=>words[t.id])]
  ]);
}

// A chapter can stay closed until the student needs the full numerical trail.
function calculation(line) {
  const preview=productPreview(line);
  const example=preview?'<div class="example"><b>原尺寸練習 · 示意值</b><p>左表重複、右表平分。省略號裡的數也有乘進去。這不是官方權重。</p>'+expression(...preview)+'</div>':'';
  return example+'<p><b>手算</b>　'+line.rule+'</p>'+expression(...line.items);
}
function fillTrail(container,key) {
  const trace=cases[trial].book[key];
  const stamp=trial+digits+printing;
  if(container.dataset.version===stamp)return;
  const opened=new Set([...container.querySelectorAll('details[open]')].map(d=>d.dataset.idx));
  container.innerHTML=trace.map((line,i)=>
    `<details class="calculation" data-idx="${i}" ${opened.has(String(i))?'open':''}>
      <summary><span>${i+1}　${line.title}</span><small>原模型　${line.real}</small></summary>
      <div>${calculation(line)}</div>
    </details>`).join('');
  container.dataset.version=stamp;
}
function reflectAll() {
  const all=[...document.querySelectorAll('details')].every(d=>d.open);
  $('all').textContent=all?'收合全部':'展開全部';
  $('all').setAttribute('aria-expanded',String(all));
}
function prepare() {
  steps.forEach((s,i)=>{
    if(i) s.querySelector('h2').insertAdjacentHTML('afterbegin','<span class="num">'+String(i).padStart(2,'0')+'</span>');
    const key=s.id;
    const trace=cases[trial].book[key];
    if(!trace)return;
    const trail=document.createElement('details');
    trail.className='trail';
    trail.innerHTML=`<summary>跟著算 · ${trace.length} 步<span>看權重與矩陣</span></summary>
      <div class="trail-controls"><button>展開本節</button> <span>原模型標示 shape，下方數值用手算尺寸。</span></div><div class="lines"></div>`;
    const lines=trail.querySelector('.lines');
    const button=trail.querySelector('button');
    const sync=()=>{
      button.textContent=lines.querySelector('details:not([open])')?'展開本節':'收合本節';
      reflectAll();
    };
    trail.ontoggle=()=>{
      if(trail.open) fillTrail(lines,key);
      sync();
    };
    lines.addEventListener('toggle',()=>{if(!lines.pending)lines.pending=requestAnimationFrame(()=>{lines.pending=null;sync();});},true);
    button.onclick=()=>{
      const expand=!!lines.querySelector('details:not([open])');
      lines.querySelectorAll('details').forEach(d=>{d.open=expand;});
    };
    s.append(trail);
  });
}
function expandAll(yes) {
  document.querySelectorAll('.trail').forEach(t=>{
    if(yes) fillTrail(t.querySelector('.lines'),t.parentElement.id);
    t.open=yes;
  });
  document.querySelectorAll('.calculation').forEach(c=>{c.open=yes;});
  reflectAll();
}
function retainSpot(action) {
  const anchor=steps[current]||steps[0];
  const offset=anchor.getBoundingClientRect().top;
  const restore=()=>{
    const delta=anchor.getBoundingClientRect().top-offset;
    if(Math.abs(delta)>1)window.scrollBy(0,delta);
    follow();
  };
  action();
  restore();
  requestAnimationFrame(restore);
}
function redraw() {
  retainSpot(()=>{
    renderExamples();
    document.querySelectorAll('.trail[open]').forEach(t=>fillTrail(t.querySelector('.lines'),t.parentElement.id));
  });
  $('status').textContent='收據 '+trial+'，下一個 token 是'+words[cases[trial].id];
}
$('all').onclick=()=>retainSpot(()=>expandAll($('all').getAttribute('aria-expanded')!=='true'));
$('digits').onchange=e=>{digits=Number(e.target.value);redraw();};
switches.forEach(button=>button.onclick=()=>{
  trial=button.dataset.case;
  switches.forEach(b=>b.setAttribute('aria-pressed',String(b===button)));
  cases[trial]=forward(receipt(trial==='A'));
  redraw();
});

let printState;
window.addEventListener('beforeprint',()=>{
  printing=true;
  printState=new Set(document.querySelectorAll('details[open]'));
  expandAll(true);
  for(const s of steps) s.insertAdjacentHTML('afterbegin','<div class="print-diagram">'+figure(s.dataset.fig||'model',s.id)+'</div>');
});
window.addEventListener('afterprint',()=>{
  printing=false;
  document.querySelectorAll('.print-diagram').forEach(d=>d.remove());
  document.querySelectorAll('details').forEach(d=>{d.open=printState.has(d);});
  redraw();
  reflectAll();
});
prepare();
renderExamples();
const target=steps.findIndex(s=>'#'+s.id===location.hash);
if(target>=0)jump(target);
else follow();
