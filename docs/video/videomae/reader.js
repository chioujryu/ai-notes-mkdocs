import {diagram, classification} from './architecture.js';
import {mountVisuals, attention} from './visuals.js';

const $ = id => document.getElementById(id);
const steps = [...document.querySelectorAll('main > section')];
const books = new Map();
const cache = new Map();
const block = id => id === 'encoder' || id === 'decoder';
let active = steps[0], overview = false, digits = 4, meta;

function format(x) {
  if (Number.isInteger(x)) return String(x);
  const value = x.toFixed(digits);
  return Number(value) === 0 ? x.toExponential(digits) : value;
}

// Gaps belong to axes, never to the numbers. A jump of one is contiguous.
function expanded(indices, size) {
  const result = [];
  indices.forEach((k,i) => {
    if (k > (indices[i-1] ?? -1) + 1) result.push(null);
    result.push(i);
  });
  if (indices.at(-1) < size-1) result.push(null);
  return result;
}

function matrix({name, shape, at, rows, cols, v}) {
  const [h,w] = [1,1,...shape].slice(-2);
  const table = expanded(rows,h).map(i => '<tr>' + expanded(cols,w).map(j => {
    const value = i === null ? (j === null ? '⋱' : '⋮') : j === null ? '⋯' : format(v[i][j]);
    return '<td>'+value+'</td>';
  }).join('')+'</tr>').join('');
  const coords = [];
  if (at.length) coords.push('固定 ['+at.join(',')+']');
  if (h>rows.length) coords.push('列 '+rows.join(','));
  if (w>cols.length) coords.push('欄 '+cols.join(','));
  return `<div class="matrix"><b>${name} <span>[${shape.join('×')}]</span></b>
    <div class="values"><table aria-label="${name}"><tbody>${table}</tbody></table></div>
    ${coords.length ? '<small>'+coords.join(' · ')+'</small>' : ''}</div>`;
}

function renderGroup(group) {
  const lines = group.lines.map(line=>'<div class="equation">'+line.map(item=>
    typeof item==='string' ? '<span class="operator">'+item+'</span>' : matrix(item)
  ).join('')+'</div>').join('');
  return `<h4>${group.title}</h4><p>${group.note}</p>${lines}`;
}

async function load(name) {
  if (!cache.has(name)) {
    cache.set(name,fetch('./data/'+name+'.json').then(response => {
      if (!response.ok) throw Error(name);
      return response.json();
    }).catch(error=>{cache.delete(name); throw error;}));
  }
  return cache.get(name);
}

function select(options, label, cls) {
  const picker = document.createElement('select');
  picker.className = cls;
  picker.setAttribute('aria-label',label);
  for (const [value,title] of options) picker.add(new Option(title,value));
  return picker;
}

function setup(section) {
  const area = section.querySelector('.workbook');
  if (!area) return;
  const id = section.id;
  const controls = document.createElement('div');
  controls.className = 'pickers';
  const panel = document.createElement('div');
  const book = {section, area, controls, panel, layer:1, op:block(id)?'ln1':'', key:''};
  books.set(id,book);
  if (block(id)) {
    const depth = id==='encoder' ? 12 : 4;
    const layer = select(Array.from({length:depth},(_,i)=>[i+1,'第 '+(i+1)+' 層']), '切換層數','layer');
    layer.onchange = () => {
      book.layer = +layer.value;
      fetchBook(book);
      sync(section);
      area.scrollIntoView();
    };
    controls.append(layer);
  }
  area.append(controls,panel);
}

function render(book) {
  if (!book.data) return;
  const {groups, heat} = book.data;
  const id = book.section.id;
  if (!book.picker && groups.length>1) {
    const options = groups.map((g,i)=>[g.op, (i+1)+' / '+groups.length+'　'+g.title]);
    book.picker = select(options,'選擇運算','op');
    book.picker.onchange = () => changeOp(book,book.picker.value,false);
    const move = n => {
      const btn = document.createElement('button');
      btn.textContent = n<0?'上式':'下式';
      btn.onclick = () => changeOp(book, groups[book.picker.selectedIndex+n].op, false);
      return btn;
    };
    book.prev = move(-1);
    book.next = move(1);
    book.controls.append(book.picker,book.prev,book.next);
  }
  const group = groups.find(g=>g.op===book.op) || groups[0];
  book.op = group.op;
  if (book.picker) {
    book.picker.disabled = false;
    book.picker.value = book.op;
    book.prev.disabled = group===groups[0];
    book.next.disabled = group===groups.at(-1);
  }
  const map = heat && book.op==='softmax' ? attention(id,book.layer,heat,format) : '';
  book.panel.innerHTML = renderGroup(group)+map;
  for (const item of book.panel.querySelectorAll('.matrix')) {
    if (item.scrollWidth>item.clientWidth) item.tabIndex = 0;
  }
  book.area.removeAttribute('aria-busy');
}

// A neighboring chapter may finish loading after a jump. Keep the heading
// under the reader's eyes fixed even when the earlier equations grow.
function preservePosition(book, update) {
  const anchor = active;
  const above = book.section !== anchor && book.area.getBoundingClientRect().bottom < 180;
  const top = above ? anchor.getBoundingClientRect().top : 0;
  update();
  if (above) window.scrollBy(0,anchor.getBoundingClientRect().top-top);
}

async function fetchBook(book) {
  if (!book) return;
  const id = book.section.id;
  const key = id + (block(id)?book.layer:'');
  if (book.key === key) return;
  book.key = key;
  preservePosition(book,()=>{
    book.area.setAttribute('aria-busy','true');
    book.data = null;
    if (book.picker) {
      book.picker.disabled = true;
      book.next.disabled = book.prev.disabled = true;
    }
    book.panel.innerHTML = '<p role="status">正在載入這一段的矩陣…</p>';
  });
  try {
    const data = await load(key);
    if (book.key!==key) return;
    book.data = data;
    preservePosition(book,()=>render(book));
  } catch {
    if (book.key!==key) return;
    book.key = '';
    book.area.removeAttribute('aria-busy');
    book.panel.innerHTML = '<p>算式暫時無法載入。<button>重新載入這一段</button></p>';
    book.panel.querySelector('button').onclick = () => fetchBook(book);
  }
}

function closeMap() {
  $('reveal').setAttribute('aria-expanded','false');
  $('reveal').textContent = '看圖';
  $('drawing').classList.remove('open');
}

function changeOp(book, op, jump) {
  book.op = op;
  overview = false;
  render(book);
  sync(book.section);
  book.area.scrollIntoView();
  if (jump) {
    closeMap();
    book.picker?.focus({preventScroll:true});
  }
}

function sync(section) {
  if (active!==section) overview = false;
  active = section;
  const {id} = section;
  const i = steps.indexOf(section);
  const book = books.get(id);
  const detail = block(id) && !overview;
  $('jump').value = id;
  $('back').disabled = i===0;
  $('next').disabled = i===steps.length-1;
  $('overview').hidden = !block(id);
  $('overview').textContent = overview ? '看細圖' : '看總圖';
  $('caption').textContent = detail ? 'Transformer Block' : 'VideoMAE · ViT-B';
  $('diagram').innerHTML = diagram(id,book?.op,book?.layer,overview);
  const link = $('diagram').querySelector('a[aria-current="step"]');
  $('compact').textContent = (detail?'第 '+book.layer+' 層　':'') + link.getAttribute('aria-label');
  $('progress').style.transform = 'scaleX('+((i+1)/steps.length)+')';
  fetchBook(book);
}

function go(section, push=true) {
  if (!section) return;
  closeMap();
  if (push && location.hash!=='#'+section.id) history.pushState(null,'','#'+section.id);
  overview = false;
  sync(section);
  section.scrollIntoView();
}

function numbers() {
  for (const id of ['point','mse']) $(id).textContent = format(meta[id]);
  for (const key of ['pred','target']) $(key==='pred'?'pred':'target-value').textContent =
    '['+meta[key].map(format).join(', ')+']';
}

async function start() {
  meta = await load('meta');
  mountVisuals(meta);
  $('classification').innerHTML = classification();
  $('sites').textContent = meta.visible.join('、');
  numbers();
  steps.forEach((section,i)=>{
    $('jump').add(new Option((i?i+'. ':'')+section.dataset.name,section.id));
    setup(section);
  });
  $('status').hidden = true;
  $('digits').onchange = () => {
    digits = +$('digits').value;
    numbers();
    for (const book of books.values()) preservePosition(book,()=>render(book));
  };
  $('reveal').onclick = () => {
    if ($('drawing').classList.contains('open')) return closeMap();
    $('drawing').classList.add('open');
    $('reveal').setAttribute('aria-expanded','true');
    $('reveal').textContent = '收圖';
  };
  $('overview').onclick = () => {overview = !overview; sync(active);};
  $('jump').onchange = () => go($($('jump').value));
  $('back').onclick = () => go(steps[steps.indexOf(active)-1]);
  $('next').onclick = () => go(steps[steps.indexOf(active)+1]);
  $('diagram').onclick = e => {
    const link = e.target.closest('a[data-step]');
    if (!link || e.ctrlKey || e.metaKey || e.shiftKey) return;
    e.preventDefault();
    const {step,op} = link.dataset;
    if (op) changeOp(books.get(step),op,true);
    else go($(step));
  };
  document.addEventListener('keydown', e => {
    if (e.key==='Escape') closeMap();
    if (e.altKey && ['ArrowLeft','ArrowRight'].includes(e.key)) {
      e.preventDefault();
      go(steps[steps.indexOf(active)+(e.key==='ArrowLeft'?-1:1)]);
    }
  });
  const byHash = () => steps.find(s=>'#'+s.id===location.hash) || steps[0];
  history.scrollRestoration = 'manual';
  window.addEventListener('hashchange',()=>go(byHash(),false));
  window.addEventListener('popstate',()=>go(byHash(),false));
  // Always read the geometry after the last scroll or layout change. Replacing
  // a previously unloaded workbook must not change which anchor we landed on.
  let queued = false;
  function follow() {
    if (queued) return;
    queued = true;
    requestAnimationFrame(()=>{
      queued = false;
      const margin = parseFloat(getComputedStyle(active).scrollMarginTop);
      const top = Math.max(margin+2, Math.min(innerHeight*.4, 230));
      const visible = steps.findLast(s=>s.getBoundingClientRect().top<=top) || steps[0];
      if (active!==visible) sync(visible);
    });
  }
  window.addEventListener('scroll',follow,{passive:true});
  const observer = new IntersectionObserver(entries=>{
    for (const entry of entries) if (entry.isIntersecting) {
      fetchBook(books.get(entry.target.id));
      observer.unobserve(entry.target);
    }
  },{rootMargin:'300px 0px'});
  if (location.hash) go(byHash(),false);
  else sync(active);
  for (const book of books.values()) observer.observe(book.section);
  document.body.dataset.ready='true';
}
start().catch(error=>{
  $('status').hidden = false;
  $('status').innerHTML = '影片資料載入失敗。<button>再試一次</button>';
  $('status').querySelector('button').onclick = ()=>location.reload();
  console.error(error);
});
