import {courses} from './courses.js';
import {diagram, equation, format, escapeText} from './render.js';

const $=id=>document.getElementById(id);
const main=document.querySelector('main');
const sections=Array.from(main.querySelectorAll('section'));
const steps=sections.map(s=>({id:s.id,...s.dataset}));
const {lesson,a,b}=document.body.dataset;
const index=courses.findIndex(c=>c[0]===lesson);
const mobile=matchMedia('(max-width: 900px)');
const number=n=>String(n).padStart(2,'0');

function chapter(i,label){
  const course=courses[i];
  return course?`<a href="../${course[0]}/"><small>${label}　${number(i+1)}</small>${course[1]}</a>`:
    '<a href="../../"><small>Foundations</small>回課程總覽</a>';
}

function mount() {
  document.body.insertAdjacentHTML('afterbegin',`
  <a class="skip" href="#story">跳到教材</a>
  <header><nav aria-label="網站與算例">
    <a class="brand" href="../../../"><svg width="27" height="29" viewBox="0 0 28 30" aria-hidden="true">
      <path fill="#234f84" d="M1 5 13 9V28L1 24Z"/><path fill="#0d756e" d="M15 9 27 5V24L15 28Z"/>
      <path fill="#96b4ca" d="M6 1 14 4 22 1V4L14 7 6 4Z"/></svg>AI Notes</a>
    <a class="directory" href="../../">Losses</a>
    <span class="chapter">${number(index+1)}　${courses[index][1]}</span>
    <div class="switch" role="group" aria-label="切換算例">
      <button data-case="A" aria-pressed="true">A　${escapeText(a)}</button>
      <button data-case="B" aria-pressed="false">B　${escapeText(b)}</button>
    </div>
    <label class="digits">小數<select id="digits" aria-label="小數位數"><option value="4">4 位</option><option value="8">8 位</option></select></label>
    <button id="expand" aria-expanded="false">展開大矩陣</button>
  </nav><div id="progress"></div></header>
  <div class="layout">
    <aside aria-label="架構圖與步驟導覽">
      <div class="pager">
        <button id="back" aria-label="上一步">←</button>
        <select id="jump" aria-label="選擇計算步驟">${steps.map((s,i)=>`<option value="${s.id}">${number(i+1)}　${escapeText(s.block)}</option>`).join('')}</select>
        <button id="next" aria-label="下一步">→</button>
        <button id="reveal" aria-controls="drawing" aria-expanded="false">看圖</button>
      </div>
      <div id="drawing">
        <div id="diagram">${diagram(steps)}</div>
        <div class="legend"><i></i>目前步驟<span>點方塊跳到對應計算</span></div>
      </div>
    </aside>
  </div>`);
  document.querySelector('.layout').append(main);
  $('story').insertAdjacentHTML('beforeend',`
    <div class="guide"><h2>跟著架構圖一起算</h2>
    <p>方塊下方是實務尺寸。算式用縮小的教學數字，每張表上方標出 shape，<b>[]</b> 代表單一數值。<b>·</b> 是矩陣乘法，<b>⊙</b> 是同位置相乘。下方算例只做前向傳播，保留精度算完才顯示近似值。</p>
    <p>特徵與權重是教學假設。展開「實際尺寸的乘法」能看見大矩陣的部分數字。切換 A、B 可重算，或直接<a href="#compare">比較兩組結果</a>。</p></div>`);
  sections.at(-1).insertAdjacentHTML('beforeend','<div id="compare"></div>');
  main.insertAdjacentHTML('beforeend',`<footer>${chapter(index-1,'上一篇')}${chapter(index+1,'下一篇')}</footer>`);
  for(const [i,s] of sections.entries()){
    const h=s.querySelector('h2');
    if(i && h)h.insertAdjacentHTML('afterbegin',`<span class="n">${number(i+1)}</span> `);
  }
}

let current=-1;
function selectStep(i){
  if(i===current)return;
  current=i;
  $('jump').selectedIndex=i;
  $('back').disabled=i===0;
  $('next').disabled=i===steps.length-1;
  $('progress').style.transform='scaleX('+(i+1)/steps.length+')';
  $('diagram').querySelector('[aria-current]')?.removeAttribute('aria-current');
  $('diagram').querySelectorAll('.layer')[i].setAttribute('aria-current','step');
}

function follow(){
  const line=(mobile.matches?document.querySelector('.pager'):document.querySelector('header')).getBoundingClientRect().bottom+46;
  const atEnd=window.scrollY+window.innerHeight>=document.documentElement.scrollHeight-1;
  selectStep(atEnd?steps.length-1:Math.max(0,sections.findLastIndex(s=>s.getBoundingClientRect().top<=line)));
}

function showDiagram(open){
  $('drawing').classList.toggle('open',open);
  $('reveal').setAttribute('aria-expanded',String(open));
  $('reveal').textContent=open?'收圖':'看圖';
}

function jump(target,updateHash=true){
  if(!target)return;
  showDiagram(false);
  if(updateHash && location.hash!=='#'+target.id)history.pushState(null,'','#'+target.id);
  target.scrollIntoView({block:'start'});
  follow();
}

function renderVisual(node,content) {
  const magnified=node.querySelector('.magnified')!==null;
  node.innerHTML=content;
  const svg=node.querySelector('svg');
  if(!svg)return;
  const panel=document.createElement('div');
  panel.className='plot';
  svg.replaceWith(panel);
  panel.append(svg);
  const button=document.createElement('button');
  button.className='enlarge';
  panel.after(button);
  function zoom(on){
    panel.classList.toggle('magnified',on);
    button.textContent=on?'還原大小':'放大圖表';
    button.setAttribute('aria-pressed',String(on));
  }
  button.onclick=()=>zoom(!panel.classList.contains('magnified'));
  zoom(magnified);
}

// Anchor to the paragraph or calculation the reader is looking at, even if
// earlier matrices wrap differently after changing precision.
function keepPosition(update) {
  const line=(mobile.matches?document.querySelector('.pager'):document.querySelector('header')).getBoundingClientRect().bottom+26;
  const points=[...main.querySelectorAll('section,h2,.calculation,[data-visual],#compare,article,p:not(.calculation p,details p)')];
  const i=points.findLastIndex(el=>el.getBoundingClientRect().top<=line);
  const top=points[i]?.getBoundingClientRect().top;
  update();
  if(i>=0){
    const point=main.querySelectorAll('section,h2,.calculation,[data-visual],#compare,article,p:not(.calculation p,details p)')[i];
    if(point)window.scrollBy(0,point.getBoundingClientRect().top-top);
  }
  follow();
}

async function start(){
  const {forward,visual}=await import('../'+lesson+'/model.js');
  const cases={A:forward('A'),B:forward('B')};
  let variant='A';
  mount();
  const previews=()=>[...main.querySelectorAll('[data-preview]')];
  function syncExpand(){
    const all=previews(), expanded=all.every(el=>el.open);
    $('expand').hidden=!all.length;
    $('expand').setAttribute('aria-expanded',String(expanded));
    $('expand').textContent=expanded?'收合大矩陣':'展開大矩陣';
  }
  function draw(){
    const digits=Number($('digits').value), fmt=v=>format(v,digits);
    const open=previews().map(el=>el.open);
    const run=cases[variant];
    for(const node of document.querySelectorAll('[data-calc]')){
      const id=node.closest('section').id;
      node.innerHTML=run.book[id].map(line=>equation(line,digits)).join('');
    }
    for(const v of document.querySelectorAll('[data-visual]'))renderVisual(v,visual(v.dataset.visual,run,fmt));
    for(const [i,el] of previews().entries())el.open=Boolean(open[i]);
    syncExpand();
    for(const btn of document.querySelectorAll('[data-case]'))btn.setAttribute('aria-pressed',String(btn.dataset.case===variant));
    $('compare').innerHTML=`<h2>比較兩組結果</h2><div class="scroll"><table><thead><tr>
      <th scope="col">觀察值</th><th scope="col">A　${escapeText(a)}</th><th scope="col">B　${escapeText(b)}</th>
      </tr></thead><tbody>${Object.keys(run.metrics).map(k=>`<tr><th scope="row">${escapeText(k)}</th>
      <td>${fmt(cases.A.metrics[k])}</td><td>${fmt(cases.B.metrics[k])}</td></tr>`).join('')}</tbody></table></div>`;
    $('compare').dataset.selected=variant;
  }
  draw();
  main.addEventListener('toggle',syncExpand,true);
  $('expand').onclick=()=>keepPosition(()=>{
    const open=$('expand').getAttribute('aria-expanded')!=='true';
    for(const el of previews())el.open=open;
    syncExpand();
  });
  for(const btn of document.querySelectorAll('[data-case]')){
    btn.onclick=()=>keepPosition(()=>{variant=btn.dataset.case;draw();});
  }
  $('digits').onchange=()=>keepPosition(draw);
  $('jump').onchange=()=>jump($($('jump').value));
  $('back').onclick=()=>jump(sections[current-1]);
  $('next').onclick=()=>jump(sections[current+1]);
  $('reveal').onclick=()=>showDiagram(!$('drawing').classList.contains('open'));
  $('diagram').onclick=e=>{
    const a=e.target.closest('a');
    if(!a || e.ctrlKey || e.metaKey)return;
    e.preventDefault();
    const target=$(a.getAttribute('href').slice(1));
    jump(target);
    target.tabIndex=-1;
    target.focus({preventScroll:true});
  };
  document.addEventListener('focusin',e=>{
    if(!e.target.closest('aside') && $('drawing').classList.contains('open'))showDiagram(false);
  });
  document.addEventListener('keydown',e=>{
    if(e.key==='Escape' && $('drawing').classList.contains('open')){
      showDiagram(false);
      $('reveal').focus({preventScroll:true});
    }
  });
  window.addEventListener('scroll',follow,{passive:true});
  window.addEventListener('resize',follow);
  if(location.hash)jump($(location.hash.slice(1)),false);
  follow();
  document.body.dataset.ready='true';
}

start().catch(error=>{
  main.insertAdjacentHTML('afterbegin','<p role="alert">算例載入失敗。請重新整理頁面，或<a href="../../">回課程總覽</a>。</p>');
  console.error(error);
});
