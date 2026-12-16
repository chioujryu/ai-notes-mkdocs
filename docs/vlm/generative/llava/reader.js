import {figure, caption} from './figures.js';
import {visuals} from './visuals.js';

const byId = id => document.getElementById(id);
const sections = [...document.querySelectorAll('main > section[id]')];
const layers = Object.fromEntries(sections.map(s => [s.id, 1]));
const books = new Map();
const runs = {};
let variant = 'A', digits = 4, current = sections[0], overview = false;

const arrow = direction => `<svg aria-hidden="true" viewBox="0 0 20 20" width="18" height="18">
  <path d="${direction === 'left' ? 'M13 3l-7 7 7 7' : 'M7 3l7 7-7 7'}" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
byId('reader').innerHTML = `
  <a class="skip" href="#story">跳到筆記</a>
  <header>
    <nav aria-label="網站與顯示設定">
      <a class="brand" href="../../../" aria-label="AI Notes 首頁">
        <svg aria-hidden="true" width="26" height="26" viewBox="0 0 28 28"><path fill="currentColor" d="M2 5l12 5 12-5v17l-12 5-12-5zm12 7v12l9-4V9z"/><circle fill="currentColor" cx="14" cy="4" r="3.6"/></svg>
        AI Notes
      </a>
      <span class="crumb">VLM　/　LLaVA-1.5</span>
      <div class="switch" role="group" aria-label="切換充電座的燈色">
        <button data-variant="A" aria-pressed="true">A 左紅</button>
        <button data-variant="B" aria-pressed="false">B 左綠</button>
      </div>
      <label class="precision"><span>小數</span><select id="digits" aria-label="小數位數"><option value="4">4 位</option><option value="8">8 位</option></select></label>
    </nav>
    <div id="progress"></div>
  </header>
  <aside class="rail" aria-label="步驟與架構圖">
    <div class="pager">
      <button id="back" aria-label="上一步" title="上一步 Alt + ←">${arrow('left')}</button>
      <select id="jump" aria-label="跳到計算步驟"></select>
      <button id="next" aria-label="下一步" title="下一步 Alt + →">${arrow('right')}</button>
      <button id="reveal" aria-controls="drawing" aria-expanded="false">看圖</button>
    </div>
    <div id="compact-step"></div>
    <div id="drawing">
      <div id="diagram"></div>
      <div class="legend"><span id="caption"></span><button id="overview">看總圖</button></div>
      <p class="help">橘框標出目前的計算。點選方塊就能跳到該步驟。</p>
    </div>
  </aside>`;

// Keep small nonzero terms (including ε) visible at either precision.
function format(value) {
  if (typeof value !== 'number' || Number.isInteger(value)) return String(value);
  const rounded = value.toFixed(digits);
  if (Number(rounded) === 0) return value.toExponential(digits);
  if (Math.abs(value) < 1 && Math.abs(Number(rounded)) === 1) return value.toFixed(8);
  return rounded;
}

const escape = text => String(text).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
function matrix({name, shape, v, at}) {
  const data = v.map(row =>
    '<tr>' + row.map(x => `<td>${escape(format(x))}</td>`).join('') + '</tr>'
  ).join('');
  return `<div class="matrix">
    <b>${escape(name)} <span>[${shape.join('×')}]</span></b>
    <div class="values"><table aria-label="${escape(name)}"><tbody>${data}</tbody></table></div>
    ${at ? `<small>${escape(at)}</small>` : ''}
  </div>`;
}

function equation(line) {
  return line.map(x => typeof x === 'string' ? `<span class="op">${escape(x)}</span>` : matrix(x)).join('');
}

// Only wide matrices need their own keyboard stop for horizontal scrolling.
function scrollableMatrices() {
  for (const box of current.querySelectorAll('.matrix')) {
    if (box.scrollWidth > box.clientWidth) box.tabIndex = 0;
    else box.removeAttribute('tabindex');
  }
}

function draw() {
  const id = current.id;
  const op = books.get(id)?.group().op || '';
  byId('diagram').innerHTML = figure(id, overview, op, layers[id]);
  const label = byId('diagram').querySelector('[aria-current="step"]').getAttribute('aria-label');
  byId('compact-step').textContent = label.split('，')[0];
  scrollableMatrices();
  byId('caption').textContent = caption(id, overview, op, layers[id]);
  byId('overview').hidden = id === 'story';
  byId('overview').textContent = overview ? '看細節' : '看總圖';
}

function activate(section) {
  current = section;
  const index = sections.indexOf(section);
  byId('jump').value = section.id;
  byId('back').disabled = index === 0;
  byId('next').disabled = index === sections.length - 1;
  byId('progress').style.transform = `scaleX(${index / (sections.length - 1)})`;
  overview = false;
  draw();
}

function readingLine() {
  const bar = byId('reveal').offsetWidth ? byId('compact-step') : document.querySelector('header');
  return bar.getBoundingClientRect().bottom + 48;
}

function follow() {
  const y = readingLine();
  const end = scrollY + innerHeight >= document.documentElement.scrollHeight - 2;
  const visible = end ? sections.at(-1) : sections.findLast(s => s.getBoundingClientRect().top <= y);
  if (visible && visible !== current) activate(visible);
}

// Anchor the actual paragraph, equation or control the reader is looking at.
// Switching precision can change line breaks in every preceding workbook.
function refresh(change, anchor) {
  if (!anchor) {
    const y = readingLine();
    const candidates = current.querySelectorAll(':scope > :not(.workbook),.tools,.paper h3,.paper p,.equation');
    anchor = [...candidates].find(el => el.getBoundingClientRect().bottom > y) || current;
  }
  const before = anchor.getBoundingClientRect().top;
  change();
  visuals(runs[variant], variant, layers, format, matrix);
  scrollBy(0, anchor.getBoundingClientRect().top - before);
  follow();
  draw();
}

function changeLayer(id, layer, anchor) {
  const family = ['vq', 'va'].includes(id) ? ['vq', 'va'] : ['lq', 'la', 'ffn', 'cache'];
  refresh(() => {
    for (const key of family) {
      layers[key] = layer;
      books.get(key).render();
    }
  }, anchor);
}

function workbook(section) {
  const id = section.id;
  const box = section.querySelector('.workbook');
  const count = runs.A.chapters[id].length;
  const title = section.dataset.name;
  box.innerHTML = `
    <div class="tools"${count === 1 && runs.A.chapters[id][0].length === 1 ? ' hidden' : ''}>
      ${count > 1 ? '<select class="layer"></select>' : ''}
      <button class="previous" aria-label="上一組算式">${arrow('left')}</button>
      <select class="operation"></select>
      <button class="following" aria-label="下一組算式">${arrow('right')}</button>
    </div>
    <div class="paper"></div>
    <button class="continue"></button>`;
  const layer = box.querySelector('.layer');
  const picker = box.querySelector('.operation');
  const paper = box.querySelector('.paper');
  const [prev, next, more] = box.querySelectorAll('button');
  const groups = () => runs[variant].chapters[id][layers[id] - 1];
  const group = () => groups()[picker.selectedIndex];
  if (layer) {
    layer.setAttribute('aria-label', title + '的層數');
    for (let i = 1; i <= count; i++) layer.add(new Option(`第 ${i} 層`, i));
    layer.onchange = () => changeLayer(id, Number(layer.value), box);
  }
  picker.setAttribute('aria-label', title + '的算式');
  // Both runs and all layers share the same sequence of operations.
  groups().forEach((g, i, list) => {
    const option = new Option(`${i+1}/${list.length}　${g.title}`, i);
    option.dataset.op = g.op;
    picker.add(option);
  });
  function render() {
    const list = groups();
    if (layer) layer.value = layers[id];
    const index = picker.selectedIndex;
    const g = group();
    prev.disabled = index === 0;
    next.disabled = index === list.length - 1;
    more.hidden = next.disabled;
    more.textContent = next.disabled ? '' : '下一組　' + list[index + 1].title;
    // Keep the equation nodes themselves as stable scroll anchors.
    if (paper.childElementCount !== g.lines.length + 2) {
      paper.innerHTML = '<h3></h3><p></p>' + '<div class="equation"></div>'.repeat(g.lines.length);
    }
    paper.children[0].textContent = g.title;
    paper.children[1].textContent = g.note;
    g.lines.forEach((line, i) => { paper.children[2+i].innerHTML = equation(line); });
  }
  function select(index) {
    picker.selectedIndex = index;
    render();
    activate(section);
  }
  picker.onchange = () => select(picker.selectedIndex);
  prev.onclick = () => select(picker.selectedIndex - 1);
  next.onclick = () => select(picker.selectedIndex + 1);
  more.onclick = () => {
    next.click();
    box.scrollIntoView({block: 'start'});
    picker.focus({preventScroll: true});
  };
  render();
  return {group, render, box, selectOp(op) {
    const index = groups().findIndex(g => g.op === op);
    if (index >= 0 && group().op !== op) select(index);
  }};
}

function reveal(open) {
  byId('reveal').setAttribute('aria-expanded', open);
  byId('reveal').textContent = open ? '收圖' : '看圖';
  byId('drawing').classList.toggle('open', open);
}

function go(section, push = true, op = '') {
  if (!section) return;
  reveal(false);
  if (push && location.hash !== '#' + section.id) history.pushState(null, '', '#' + section.id);
  const book = books.get(section.id);
  if (op && book) book.selectOp(op);
  activate(section);
  const target = op && book ? book.box : section;
  target.scrollIntoView({block: 'start'});
}

function navigation() {
  sections.forEach((s, i) => byId('jump').add(new Option(
    (i ? `${i} / ${sections.length - 1}` : '開場') + '　' + s.dataset.name, s.id
  )));
  byId('jump').onchange = e => go(sections[e.target.selectedIndex]);
  const step = delta => go(sections[sections.indexOf(current) + delta]);
  byId('back').onclick = () => step(-1);
  byId('next').onclick = () => step(1);
  byId('reveal').onclick = () => reveal(!byId('drawing').classList.contains('open'));
  byId('overview').onclick = () => { overview = !overview; draw(); };
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && byId('drawing').classList.contains('open')) {
      reveal(false);
      byId('reveal').focus();
    }
    if (!e.altKey || !['ArrowLeft', 'ArrowRight'].includes(e.key)) return;
    e.preventDefault();
    step(e.key === 'ArrowRight' ? 1 : -1);
  });
  document.addEventListener('click', e => {
    const link = e.target.closest('a[href^="#"]');
    if (!link || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    const section = sections.find(s => '#' + s.id === link.getAttribute('href'));
    if (!section) return;
    e.preventDefault();
    if (link.dataset.layer) changeLayer(section.id, Number(link.dataset.layer), current);
    go(section, true, link.dataset.op);
    if (e.detail === 0) {
      section.tabIndex = -1;
      section.focus({preventScroll:true});
    }
  });
  byId('digits').onchange = e => {
    digits = Number(e.target.value);
    refresh(() => books.forEach(book => book.render()));
  };
  const buttons = document.querySelectorAll('button[data-variant]');
  for (const button of buttons) button.onclick = () => {
    if (variant === button.dataset.variant) return;
    variant = button.dataset.variant;
    buttons.forEach(b => b.setAttribute('aria-pressed', b.dataset.variant === variant));
    refresh(() => books.forEach(book => book.render()));
  };
  const restore = () => go(sections.find(s => '#' + s.id === location.hash) || sections[0], false);
  history.scrollRestoration = 'manual';
  window.addEventListener('popstate', restore);
  window.addEventListener('resize', () => { follow(); scrollableMatrices(); });
  window.addEventListener('scroll', follow, {passive:true});
  restore();
}

async function init() {
  byId('reader').inert = true;
  await Promise.all(['A', 'B'].map(async key => {
    const response = await fetch(`./${key}.json`);
    if (!response.ok) throw Error(`${key}.json · HTTP ${response.status}`);
    runs[key] = await response.json();
  }));
  for (const s of sections) {
    if (s.querySelector('.workbook')) books.set(s.id, workbook(s));
  }
  visuals(runs[variant], variant, layers, format, matrix);
  byId('status').hidden = true;
  navigation();
  byId('reader').inert = false;
  document.body.dataset.ready = 'true';
}
init().catch(error => {
  byId('reader').inert = false;
  byId('status').hidden = false;
  byId('status').textContent = '無法載入算式與架構圖，請重新整理網頁再試一次。';
  console.error(error);
});
