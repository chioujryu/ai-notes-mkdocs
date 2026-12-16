import {figure} from './figures.js';
import {fetchSection, format} from './tensors.js';
import {work, matrix, operations} from './workbook.js';
import {inspector} from './inspector.js';
import {scores, sigmoidSteps, trace} from './results.js';
import {plot} from './plots.js';

const el = id=>document.getElementById(id);
const arrow = left=>`<svg aria-hidden="true" width="20" height="20" viewBox="0 0 20 20">
  <path fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" d="${left?'M13 3l-7 7 7 7':'M7 3l7 7-7 7'}"/></svg>`;
const sections = [...document.querySelectorAll('main > section')];
const books = new Map();
let current = sections[0], overview = false;
const fmt = n=>format(n,Number(el('digits').value));
const run = ()=>document.body.dataset.run;

// Keep the paragraph or inspector in view even when earlier equations reflow.
function pin(findNode, update) {
  const y = findNode().getBoundingClientRect().top;
  update();
  const diff = findNode().getBoundingClientRect().top-y;
  if (diff) scrollBy(0,diff);
}
function readingLine() {
  const bar = el('reveal').offsetWidth ? el('compact-step') : document.querySelector('header');
  return bar.getBoundingClientRect().bottom+48;
}
function anchor() {
  const y = readingLine(), section = current;
  const targets = () => section.querySelectorAll('h2, p, .tools, .plot, .equation, .inspector summary, .inspect-grid, #sigmoid-steps tr, tr[data-label]');
  // The old elements may be detached by innerHTML; measure their replacements.
  const index = [...targets()].findIndex(node=>node.getBoundingClientRect().bottom>y);
  return ()=>targets()[index] || section;
}
function draw() {
  const {id,dataset} = current;
  const book = books.get(id);
  const [op,name] = operations(id)[book?.index() ?? 0];
  el('diagram').innerHTML = figure(id,op,overview);
  el('caption').textContent = overview || id==='story' ? '圖 1　四路模型總圖' : name;
  el('compact-step').textContent = name;
  el('overview').hidden = id==='story';
  el('overview').textContent = overview?'看細節':'看總圖';
  el('diagram').setAttribute('aria-label',dataset.name);
}
function activate(s) {
  current = s;
  const index = sections.indexOf(s);
  el('jump').value = s.id;
  el('back').disabled = index===0;
  el('next').disabled = index===sections.length-1;
  el('progress').style.transform = `scaleX(${index/(sections.length-1)})`;
  overview = false;
  draw();
}
function follow() {
  const y = readingLine();
  const s = sections.findLast(node=>node.getBoundingClientRect().top<=y) || sections[0];
  if (s!==current) activate(s);
}

function workbook(section) {
  const {id} = section;
  const box = section.querySelector('.workbook');
  const options = operations(id);
  box.innerHTML = `<div class="tools" ${options.length===1?'hidden':''}>
    <button class="prev" aria-label="上一組算式">${arrow(true)}</button>
    <select class="operation" aria-label="${section.dataset.name}的算式"></select>
    <button class="more" aria-label="下一組算式">${arrow(false)}</button>
    </div><div class="paper"><p role="status">正在讀取本段數值…</p></div>
    <details class="inspector" hidden></details><button class="continue" hidden></button>`;
  const find = cls=>box.querySelector('.'+cls);
  const picker = find('operation'), paper = find('paper');
  const inspect = inspector(find('inspector'));
  options.forEach(([op,name],i)=>picker.add(new Option(`${i+1} / ${options.length}　${name}`,op)));
  const index = ()=>picker.selectedIndex;
  const hasPlot = ['input','pool'].includes(id)||/^(acc|gyro|audio)[12]$/.test(id);
  function render(raw, reset=false) {
    const op = picker.value;
    const {source,layer,line,note} = work(id,op,raw,run());
    const image = hasPlot ? plot(id,op,source,layer,fmt) : '';
    const pos = [...paper.querySelectorAll('.matrix')].map(m=>m.scrollLeft);
    const equation = line.map(x=>typeof x==='string'?`<span class="op">${x}</span>`:matrix(x,fmt)).join('');
    const steps = op==='sigmoid' ? `<div id="sigmoid-steps">${sigmoidSteps(layer,fmt)}</div>` : '';
    paper.innerHTML = `<h3>${options[index()][1]}</h3><p>${note}</p>
      <div class="plot">${image}</div><div class="equation">${equation}</div>${steps}`;
    paper.querySelectorAll('.matrix').forEach((m,i)=>{
      if (!reset) m.scrollLeft = pos[i] || 0;
      if (m.clientWidth>=m.scrollWidth) m.removeAttribute('tabindex');
    });
    find('inspector').hidden = false;
    inspect(line.filter(x=>typeof x!=='string'),fmt,reset);
    const summary = section.querySelector('.trace');
    if (summary) summary.textContent = trace(id,layer,fmt);
    find('prev').disabled = index()===0;
    find('more').disabled = index()===options.length-1;
    const next = options[index()+1];
    find('continue').hidden = !next;
    find('continue').textContent = next ? '下一組　'+next[1] : '';
  }
  function select(op,changed=op!==picker.value) {
    picker.value=op;
    const raw = books.get(id).raw;
    if (raw) render(raw,changed);
    activate(section);
  }
  picker.onchange = ()=>select(picker.value,true);
  find('prev').onclick = ()=>select(options[index()-1][0]);
  find('more').onclick = ()=>select(options[index()+1][0]);
  find('continue').onclick = ()=>{
    find('more').click();
    box.scrollIntoView();
    picker.focus({preventScroll:true});
  };
  find('tools').inert=true;
  return {box,index,render,select};
}

function results(raw) {
  const {bars,table} = scores(raw,fmt);
  el('comparison').innerHTML = bars;
  el('all-scores').innerHTML = table;
}
async function loadSection(section) {
  const book = books.get(section.id);
  if (!book || book.status==='pending' || book.raw) return;
  book.status='pending';
  try {
    const raw = await fetchSection(section.id);
    // Loading an earlier chapter must not push a deep-linked target out of sight.
    pin(()=>current,()=>{
      book.render(raw);
      book.raw = raw;
      section.dataset.loaded='true';
      const tools = section.querySelector('.tools');
      if (tools) tools.inert = false;
    });
    book.status='ready';
  } catch (error) {
    book.status='error';
    const host = section.querySelector('.paper') || el('comparison');
    host.innerHTML='<p role="alert">本段數值載入失敗，請確認網路連線。</p><button>重新載入這一段</button>';
    host.querySelector('button').onclick=()=>loadSection(section);
    console.error(error);
  }
}
function refresh(variant) {
  pin(anchor(),()=>{
    document.body.dataset.run = variant;
    for(const button of document.querySelectorAll('[data-variant]'))
      button.setAttribute('aria-pressed',button.dataset.variant===variant);
    for (const book of books.values()) if (book.raw) book.render(book.raw);
  });
}
function reveal(open) {
  el('reveal').textContent = open ? '收圖' : '看圖';
  el('reveal').setAttribute('aria-expanded',open);
  el('drawing').classList.toggle('open',open);
}
function go(section,op,push=true) {
  if (!section) return;
  reveal(false);
  if (push && location.hash!=='#'+section.id) history.pushState(null,'','#'+section.id);
  const book = books.get(section.id);
  if (op && book?.select) book.select(op);
  else activate(section);
  loadSection(section);
  (op && book?.box ? book.box : section).scrollIntoView();
}

function start() {
  document.body.dataset.run = 'A';
  const observer = new IntersectionObserver(entries=>{
    for(const e of entries) if(e.isIntersecting){
      observer.unobserve(e.target);
      loadSection(e.target);
    }
  }, {rootMargin:'300px 0px'});
  sections.forEach((s,i)=>{
    el('jump').add(new Option((i?`${i} / ${sections.length-1}`:'開場')+'　'+s.dataset.name,s.id));
    if (i===0) { s.dataset.loaded='true'; return; }
    books.set(s.id,s.id==='scores'?{render:results,index:()=>0}:workbook(s));
    observer.observe(s);
  });
  el('back').innerHTML=arrow(true);
  el('next').innerHTML=arrow(false);
  const move = n=>go(sections[sections.indexOf(current)+n]);
  el('back').onclick=()=>move(-1);
  el('next').onclick=()=>move(1);
  el('jump').onchange=e=>go(el(e.target.value));
  el('reveal').onclick=()=>reveal(!el('drawing').classList.contains('open'));
  el('overview').onclick=()=>{overview=!overview;draw();};
  el('digits').onchange=()=>refresh(run());
  for (const button of document.querySelectorAll('[data-variant]'))
    button.onclick=()=>refresh(button.dataset.variant);
  document.addEventListener('keydown',e=>{
    if(e.key==='Escape' && el('drawing').classList.contains('open')){
      reveal(false);
      el('reveal').focus();
    }
    if(!e.altKey || !['ArrowLeft','ArrowRight'].includes(e.key)) return;
    e.preventDefault();
    move(e.key==='ArrowLeft'?-1:1);
  });
  document.addEventListener('click',e=>{
    const link=e.target.closest('a[href^="#"]');
    if (!link || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    const s=el(link.getAttribute('href').slice(1));
    if(!sections.includes(s)) return;
    e.preventDefault();
    go(s,link.dataset.op);
    if (e.detail===0) {
      const focus=s.querySelector('.tools:not([hidden]):not([inert]) .operation')||s.querySelector('.workbook')||s;
      if(!focus.matches('select')) focus.tabIndex=-1;
      focus.focus({preventScroll:true});
    }
  });
  const restore=()=>go(sections.find(s=>'#'+s.id===location.hash)||sections[0],null,false);
  history.scrollRestoration='manual';
  window.addEventListener('popstate',restore);
  window.addEventListener('scroll',follow,{passive:true});
  window.addEventListener('resize',follow);
  restore();
  document.body.dataset.ready='true';
}
start();
