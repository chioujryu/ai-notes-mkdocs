import {productPreview} from '../../javascripts/lesson-math.js';

const labels={pixels:'像素與切塊',patch:'投影與位置',vit:'ViT',merge:'合併器',fusion:'詞表與圖文交錯',
  delta:'Gated DeltaNet',memory:'記憶與讀出',gated:'門控注意力',ffn:'SwiGLU',output:'LM Head 與選字',
  feature:'片段與時間',encoder:'時序編碼器',boundary:'切點與顯著度',role:'角色機率',compatibility:'有向配對',search:'束搜尋'};

function modelGroups(run){
  const groups=[];
  function add(key,lines,i){
    groups.push({key,layer:i,title:(i?'第 '+i+' 層 · ':'')+labels[key],lines});
  }
  add('pixels',run.book.pixels);
  add('patch',run.book.patch);
  run.vision.forEach((v,i)=>add('vit',v.lines,i+1));
  add('merge',run.book.merge);
  add('fusion',run.book.fusion);
  run.layers.forEach((layer,i)=>{
    for(const [key,lines] of Object.entries(layer.pages))add(key,lines,i+1);
  });
  add('output',run.book.output);
  return groups;
}
export function stepsFor(key,extractor,planner,proposed){
  if(key in proposed.book)return [{key,title:labels[key],lines:proposed.book[key]}];
  if(key==='planner')return modelGroups(planner).slice(0,-1);
  if(key==='choice')return modelGroups(planner).slice(-1);
  if(key==='clip'){
    const groups=modelGroups(extractor);
    const last=groups.at(-1);
    last.title='取末位置向量';
    last.lines=last.lines.slice(0,last.lines.findIndex(l=>l.title==='取最後一個輸入位置')+1);
    return groups;
  }
  return modelGroups(extractor).filter(g=>g.key===key);
}

export function targetIndex(groups,key,layer){
  const match=groups.findIndex(g=>g.key===key&&g.layer===layer);
  return match>=0?match:groups.findIndex(g=>g.key===key);
}

export function fmt(value,digits){
  if(typeof value==='string')return value;
  if(value===-Infinity)return '−∞';
  if(Number.isInteger(value))return String(value);
  return Math.abs(value)<10**(1-digits)?value.toExponential(digits-1):value.toFixed(digits);
}

function operand([name,x,shape],digits) {
  const cells=x.map(row=>row.map(v=>fmt(v,digits)));
  const width=Math.max(...cells.flat().map(s=>s.length));
  const lines=cells.map(row=>row.map(s=>s.padStart(width)).join('  ')).join('\n');
  return `<span class="operand"><b>${name} <small>[${shape||x.length+' × '+x[0].length}]</small></b><span class="matrix" tabindex="0">${lines}</span></span>`;
}
function expression(items,digits){
  return '<div class="expression">'+items.map(part=>Array.isArray(part)?operand(part,digits):
    part==='↵'?'</div><div class="expression">':'<i>'+part+'</i>').join('')+'</div>';
}
function lineHTML(line,index,digits){
  const preview=productPreview(line);
  return `<div class="calculation">
    <h4>${index+1}　${line.title}</h4>
    <div class="shape">原尺寸　${line.real}</div>
    <p>${line.rule}</p>
    ${preview?'<details class="sample"><summary>看原尺寸 A · B = C 的數值節選</summary>'+expression(preview,digits)+'</details>':''}
    <div class="mathlabel">完整小算例</div>${expression(line.items,digits)}
    </div>`;
}
const options=values=>values.map((v,i)=>`<option value="${i}">${v}</option>`).join('');
// Render only the current equation unless the reader explicitly unfolds this group.
export function workbook(el,readGroups,readDigits,changed){
  let group=0, index=0, all=false;
  const key=el.dataset.calc;
  el.innerHTML=`<div class="layer"><label>${key==='planner'?'9B 模組':key==='clip'?'4B 模組':'選擇層數'}
    <select class="group"></select></label></div>
    <div class="equations"><select class="line" aria-label="選擇算式"></select>
    <button class="prev">上一式</button><button class="more">下一式</button>
    <button class="expand">展開本段</button></div><div class="result"></div>`;
  const find=selector=>el.querySelector('.'+selector);
  function render(){
    const groups=readGroups();
    const page=groups[group], lines=page.lines;
    find('layer').hidden=groups.length===1;
    find('group').innerHTML=options(groups.map(g=>g.title));
    find('group').selectedIndex=group;
    find('line').innerHTML=options(lines.map((l,i)=>(i+1)+' / '+lines.length+'　'+l.title));
    find('line').selectedIndex=index;
    find('prev').disabled=index===0;
    find('more').disabled=index===lines.length-1;
    find('expand').textContent=all?'收合本段':'展開本段';
    find('expand').setAttribute('aria-expanded',String(all));
    const opened=[...el.querySelectorAll('.sample')].map(d=>d.open);
    find('result').innerHTML=all?lines.map((line,i)=>lineHTML(line,i,readDigits())).join(''):
      lineHTML(lines[index],index,readDigits());
    el.querySelectorAll('.sample').forEach((d,i)=>d.open=!!opened[i]);
    el.dataset.stage=page.key;
    el.dataset.layer=page.layer||'';
  }
  function select(i){
    index=i;
    all=false;
    render();
    changed(el);
  }
  find('group').onchange=e=>{group=e.target.selectedIndex;select(0);};
  find('line').onchange=e=>select(e.target.selectedIndex);
  find('prev').onclick=()=>select(index-1);
  find('more').onclick=()=>select(index+1);
  find('expand').onclick=()=>{all=!all;render();changed(el);};
  render();
  return render;
}
