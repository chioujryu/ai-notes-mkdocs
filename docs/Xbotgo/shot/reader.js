import {diagram} from './architecture.js';
import {pitch,field} from './pitch.js';
import {decode,dependencies,operations,lesson,scores} from './workbook.js';
import {renderEvents} from './events.js';
import {inspector} from '../../vlm/multimodal/multi-stream-tcn/inspector.js';
import {format} from '../../vlm/multimodal/multi-stream-tcn/tensors.js';

const $ = id=>document.getElementById(id);
const sections=[...document.querySelectorAll('main > section')];
const books=new Map(), requests=new Map();
const variant=()=>document.body.dataset.case;
const fmt=n=>format(n,+$('digits').value);
const arrow=left=>`<svg aria-hidden="true" width="20" height="20" viewBox="0 0 20 20"><path d="${left?'M13 3l-7 7 7 7':'M7 3l7 7-7 7'}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" stroke="currentColor" fill="none"/></svg>`;
let current=sections[0], overview=false;

function frames(index) {
  for(const v of ['A','B']) $('pitch'+v).innerHTML=pitch(v,index);
  document.querySelectorAll('[data-frame]').forEach(b=>b.setAttribute('aria-pressed',+b.dataset.frame===index));
  $('moment').textContent='圖 1　'+[
    '起腳前一秒。兩邊的球都在同一位置，先找出右側球門屬於哪一隊。',
    '球剛離腳。A 是橘隊前鋒攻門，B 是藍隊後衛往自家球門傳。',
    '半秒後，兩顆球都更靠近球門。只看球路，很容易把 B 也剪進精華。'
  ][index];
}
function flags() {
  return {threshold:+$('threshold').value,gap:+$('gap').value,correct:$('correct').checked};
}
function plot(data) {
  const options=flags();
  const {plot,verdict}=renderEvents(scores(data.A),scores(data.B),variant(),options,fmt);
  document.querySelector('output[for="threshold"]').textContent=options.threshold.toFixed(2);
  $('plot').innerHTML=plot;
  $('verdict').innerHTML=verdict;
}

function slice(indices,size) {
  const marked=[];
  let last=-1;
  for(const i of indices) {
    if(i-last>1) marked.push(null);
    marked.push(i);
    last=i;
  }
  if(last<size-1) marked.push(null);
  return marked;
}
function matrix({name,tensor,rows,cols}) {
  const [h,w]=tensor.shape.slice(-2);
  const rr=slice(rows,h), cc=slice(cols,w);
  const header=cc.map(j=>`<th scope="col">${j??''}</th>`).join('');
  const body=rr.map(r=>{
    if(r===null) return `<tr class="omit"><th></th><td colspan="${cc.length}">⋮</td></tr>`;
    const cells=cc.map(c=>c===null?'<td class="omit">⋯</td>':
      `<td${(w===96 && c===48)||(h===96 && r===48)?' class="hot"':''}>${fmt(tensor.at(0,r,c))}</td>`).join('');
    return `<tr><th scope="row">${r}</th>${cells}</tr>`;
  }).join('');
  return `<div class="operand"><b>${name} <span>[${tensor.shape.join('×')}]</span></b>
    <div class="matrix" role="region" tabindex="0" aria-label="${name}矩陣，可左右捲動">
    <table><thead><tr><th></th>${header}</tr></thead><tbody>${body}</tbody></table></div></div>`;
}

function workbook(section) {
  const id=section.id, options=operations(id);
  const box=section.querySelector('.workbook');
  box.innerHTML=`<div class="tools">
    <button class="prev" aria-label="上一組算式">${arrow(true)}</button>
    <select class="operation" aria-label="${section.dataset.name}的算式"></select>
    <button class="more" aria-label="下一組算式">${arrow(false)}</button>
    <b class="case"></b>
  </div><div class="paper"><p role="status">正在讀取這一步的矩陣…</p></div>
  <details hidden class="inspector"></details><button class="continue" hidden></button>`;
  const find=cls=>box.querySelector('.'+cls);
  const picker=find('operation'), inspect=inspector(find('inspector')), paper=find('paper');
  options.forEach(([op,name],i)=>picker.add(new Option(`${i+1}/${options.length}　${name}`,op)));
  const op=()=>picker.value;
  function render(reset=false) {
    const book=books.get(id);
    const next=options[picker.selectedIndex+1];
    find('prev').disabled=!picker.selectedIndex;
    find('more').disabled=!next;
    find('case').textContent=variant()==='A'?'A 射門':'B 回傳';
    if (!book.data) return;
    const {lines,note}=lesson(id,op(),book.data[variant()],flags().correct);
    const positions=[...paper.querySelectorAll('.matrix')].map(m=>m.scrollLeft);
    const term=m=>typeof m==='string'?`<span class="op${m==='⋅'?' multiply':''}">${m}</span>`:matrix(m);
    const equations=lines.map(line=>`<div class="equation">${line.map(term).join('')}</div>`).join('');
    paper.innerHTML=`<p>${note}</p>${equations}`;
    paper.querySelectorAll('.matrix').forEach((m,i)=>{
      if (!reset) m.scrollLeft=positions[i]||0;
      if (m.scrollWidth<=m.clientWidth) m.removeAttribute('tabindex');
    });
    const operands=lines.flat().filter(m=>typeof m!=='string');
    const unique=[...new Map(operands.map(m=>[m.name,m])).values()];
    find('inspector').hidden=false;
    inspect(unique,fmt,reset);
    find('continue').hidden=!next;
    find('continue').textContent=next?'接著算　'+next[1]:'';
    if (id==='scores') plot(book.data);
  }
  function set(value) {
    picker.value=value;
    render(true);
  }
  const move=offset=>go(section,options[picker.selectedIndex+offset][0]);
  find('prev').onclick=()=>move(-1);
  find('more').onclick=()=>move(1);
  find('continue').onclick=()=>{move(1);picker.focus({preventScroll:true});};
  picker.onchange=()=>go(section,op());
  return {box,op,set,render,paper};
}

function fetchData(name) {
  if(!requests.has(name)) {
    const pending=fetch(`./data/${name}.json`).then(r=>{
      if(!r.ok) throw new Error('HTTP '+r.status);
      return r.json();
    }).then(raw=>({A:decode(raw,'A'), B:decode(raw,'B')}))
      .catch(error=>{requests.delete(name); throw error;});
    requests.set(name,pending);
  }
  return requests.get(name);
}
// Anchor a stable paragraph, equation or control while earlier chapters change height.
function readingLine() {
  return ($('reveal').offsetWidth?$('compact'):document.querySelector('header')).getBoundingClientRect().bottom+48;
}
function pin(update) {
  const at=readingLine();
  const candidates=()=>current.querySelectorAll('h1,h2,h3,p,figure,.tools,.equation,summary,.inspect-grid,.filters,#plot,#verdict');
  const n=[...candidates()].findIndex(x=>x.getBoundingClientRect().bottom>at);
  const target=()=>candidates()[n]||current;
  const y=target().getBoundingClientRect().top;
  update();
  const diff=target().getBoundingClientRect().top-y;
  if(diff) window.scrollBy(0,diff);
}
async function load(section) {
  const book=books.get(section.id);
  if (!book || book.pending || book.data) return;
  book.pending=true;
  try {
    const keys=dependencies(section.id);
    const payload=await Promise.all(keys.map(fetchData));
    const bundle=v=>Object.fromEntries(keys.map((k,i)=>[k,payload[i][v]]));
    book.data={A:bundle('A'),B:bundle('B')};
    if(section===current) book.render();
    else pin(()=>book.render());
    section.dataset.loaded='true';
  } catch(error) {
    book.data=null;
    book.paper.innerHTML='<p role="alert">這一段的資料無法載入。確認網路連線後再試一次。</p><button>重新載入</button>';
    book.paper.querySelector('button').onclick=()=>load(section);
    console.error(error);
  } finally {book.pending=false;}
}

function draw() {
  const id=current.id;
  const op=books.get(id)?.op()??'intro';
  const title=operations(id).find(entry=>entry[0]===op)[1];
  const overall=overview || op==='intro';
  $('caption').textContent=overall?'Shot 模型總圖':title;
  $('compact').textContent=current.dataset.name+(op==='intro'?'':'　·　'+title);
  $('overview').hidden=op==='intro';
  $('overview').textContent=overview?'看細節':'看總圖';
  $('diagram').innerHTML=diagram(id,op,overall);
  const marker=$('diagram').querySelector('[aria-current="step"]');
  const panel=$('drawing');
  if(!panel.clientHeight || !marker) return;
  const a=marker.getBoundingClientRect(), b=panel.getBoundingClientRect();
  if(a.bottom>b.bottom||a.top<b.top+46) panel.scrollTop+=a.top-b.top-panel.clientHeight*.45;
}
function activate(section) {
  current=section;
  const index=sections.indexOf(current);
  $('jump').value=section.id;
  $('back').disabled=index===0;
  $('next').disabled=index===sections.length-1;
  $('progress').style.transform='scaleX('+index/(sections.length-1)+')';
  overview=false;
  draw();
}
function follow() {
  const y=readingLine();
  const s=sections.findLast(x=>x.getBoundingClientRect().top<=y)??sections[0];
  if(current!==s) activate(s);
}
function reveal(open) {
  $('drawing').classList.toggle('open',open);
  $('reveal').textContent=open?'收圖':'看圖';
  $('reveal').setAttribute('aria-expanded',open);
  if(open) draw();
}
function go(section,op,push=true) {
  reveal(false);
  const book=books.get(section.id);
  if(op && book) book.set(op);
  activate(section);
  load(section);
  const hash='#'+section.id;
  if(push && hash!==location.hash) history.pushState(null,'',hash);
  (op && book ? book.box : section).scrollIntoView({block:'start'});
}
function refresh(v) {
  pin(()=>{
    document.body.dataset.case=v;
    document.querySelectorAll('[data-variant]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.variant===v));
    for(const book of books.values()) book.render();
  });
}
function start() {
  frames(1);
  document.querySelectorAll('[data-frame]').forEach(b=>b.onclick=()=>frames(+b.dataset.frame));
  document.querySelectorAll('[data-variant]').forEach(b=>b.onclick=()=>refresh(b.dataset.variant));
  $('digits').onchange=()=>refresh(variant());
  for (const id of ['gap','threshold','correct']) $(id).oninput=()=>books.get('scores').render();
  const observer=new IntersectionObserver(entries=>{
    for (const entry of entries) if(entry.isIntersecting) {
      observer.unobserve(entry.target);
      load(entry.target);
    }
  },{rootMargin:'300px 0px'});
  for(const section of sections) {
    const id=section.id;
    $('jump').add(new Option(section.dataset.name,id));
    const chart=section.querySelector('.receptive div');
    if(chart) chart.innerHTML=field(+id.slice(1));
    if(section.querySelector('.workbook')){
      const book=workbook(section);
      books.set(id,book);
      book.render();
      observer.observe(section);
    } else section.dataset.loaded='true';
  }
  $('back').innerHTML=arrow(true);
  $('next').innerHTML=arrow(false);
  function move(delta) {
    const s=sections[sections.indexOf(current)+delta];
    if(s) go(s);
  }
  $('jump').onchange=()=>go($($('jump').value));
  $('back').onclick=()=>move(-1);
  $('next').onclick=()=>move(1);
  $('reveal').onclick=()=>reveal(!$('drawing').classList.contains('open'));
  $('overview').onclick=()=>{overview=!overview;draw();};
  document.addEventListener('click',e=>{
    const a=e.target.closest('a[href^="#"]');
    if(!a||e.ctrlKey||e.metaKey||e.shiftKey||e.altKey) return;
    const s=$(a.getAttribute('href').slice(1));
    if(!sections.includes(s)) return;
    e.preventDefault();
    go(s,a.dataset.op);
    if(e.detail===0){
      const target=s.querySelector('.operation:not(:disabled)')||s;
      if(target===s) s.tabIndex=-1;
      target.focus({preventScroll:true});
    }
  });
  document.addEventListener('keydown',e=>{
    if(e.key==='Escape' && $('drawing').classList.contains('open')){
      reveal(false);
      $('reveal').focus();
    }
    if(e.altKey && ['ArrowRight','ArrowLeft'].includes(e.key)){
      e.preventDefault();
      move(e.key==='ArrowRight'?1:-1);
    }
  });
  history.scrollRestoration='manual';
  const restore=()=>go(sections.find(x=>'#'+x.id===location.hash)??sections[0],null,false);
  window.addEventListener('popstate',restore);
  window.addEventListener('scroll',follow,{passive:true});
  window.addEventListener('resize',()=>{follow();draw();});
  restore();
  document.body.dataset.ready='true';
}
start();
