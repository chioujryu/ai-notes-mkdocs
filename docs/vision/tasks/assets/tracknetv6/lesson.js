import {figure,caption,groupIndex} from './figures.js';

const $ = id => document.getElementById(id);
const sections = [...document.querySelectorAll('main section')];
const compact = matchMedia('(max-width:920px)');
const path = 'assets/tracknetv6/';
const src = name => path + name + '.png';
let active = -1, overview = false;
const fmt = x => Number(x).toFixed(Number($('digits').value));
const rows = (title,cells) => '<tr><th scope="row">'+title+'</th>'+cells.map(c=>'<td>'+c+'</td>').join('')+'</tr>';
function table(labels,body) {
  return '<div class="table-scroll" tabindex="0"><table><thead><tr>'+labels.map(l=>'<th scope="col">'+l+'</th>').join('')+
    '</tr></thead><tbody>'+body+'</tbody></table></div>';
}

function draw() {
  const step = sections[active].id;
  const index=sections[active].querySelector('.workbook select')?.selectedIndex ?? 0;
  $('diagram').innerHTML = figure(step,overview,index);
  $('caption').textContent = caption(step,overview);
  $('overview').hidden = ['story','input','pyramid'].includes(step);
  $('overview').textContent = overview ? '看細節' : '看總圖';
}
function activate(i) {
  if (active === i) return;
  active = i;
  $('jump').selectedIndex = i;
  $('back').disabled = i===0;
  $('next').disabled = i===sections.length-1;
  $('progress').style.transform = 'scaleX('+(i+1)/sections.length+')';
  overview = false;
  draw();
}
function follow() {
  const y = (compact.matches ? document.querySelector('.pager') : document.querySelector('header')).getBoundingClientRect().bottom+58;
  const last = window.scrollY+innerHeight >= document.documentElement.scrollHeight-2;
  activate(last ? sections.length-1 : Math.max(0,sections.findLastIndex(s=>s.getBoundingClientRect().top<=y)));
}
function reveal(open) {
  $('reveal').setAttribute('aria-expanded',open);
  $('reveal').textContent = open ? '收圖' : '看圖';
  $('drawing').classList.toggle('open',open);
}
function go(i,push=true) {
  if (i<0 || i>=sections.length) return;
  reveal(false);
  const section = sections[i];
  if (push && location.hash !== '#'+section.id) history.pushState(null,'','#'+section.id);
  activate(i);
  section.scrollIntoView({block:'start'});
}
function navigation() {
  sections.forEach((s,i)=>$('jump').add(new Option((i+1)+' / '+sections.length+'　'+s.dataset.name,s.id)));
  $('jump').onchange = e=>go(e.target.selectedIndex);
  $('next').onclick = ()=>go(active+1);
  $('back').onclick = ()=>go(active-1);
  $('reveal').onclick = ()=>reveal(!$('drawing').classList.contains('open'));
  $('overview').onclick = ()=>{overview=!overview;draw();};
  document.addEventListener('click',e=>{
    const link = e.target.closest('a[href^="#"]');
    if(!link || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    const i = sections.findIndex(s=>'#'+s.id===link.getAttribute('href'));
    if (i<0) return;
    e.preventDefault();
    if(link.dataset.slot!==undefined){
      const picker=sections[i].querySelector('.workbook select');
      if(picker && !link.hasAttribute('aria-current')){
        picker.selectedIndex=groupIndex(sections[i].id,picker.selectedIndex,Number(link.dataset.slot));
        picker.dispatchEvent(new Event('change'));
      }
    }
    go(i);
    if(e.detail===0) {
      sections[i].tabIndex=-1;
      sections[i].focus({preventScroll:true});
    }
  });
  document.addEventListener('keydown',e=>{
    if (e.key==='Escape') reveal(false);
    if (!e.altKey || !['ArrowLeft','ArrowRight'].includes(e.key)) return;
    e.preventDefault();
    go(active+(e.key==='ArrowRight'?1:-1));
  });
  const hash = ()=>go(Math.max(0,sections.findIndex(s=>'#'+s.id===location.hash)),false);
  window.addEventListener('popstate',hash);
  window.addEventListener('resize',follow);
  window.addEventListener('scroll',follow,{passive:true});
  if(location.hash) hash(); else follow();
}

function cell(v) {
  return Number.isInteger(v) ? String(v) : fmt(v);
}
function matrix({name,shape,v,at}) {
  const excerpt = shape.at(-1)>v[0].length || (shape.at(-2) || 1)>v.length;
  const body = v.map(row=>'<tr>'+row.map(x=>'<td>'+cell(x)+'</td>').join('')+'</tr>').join('');
  return '<div class="matrix"><b>'+name+' <span>['+shape.join('×')+']</span></b>'+
    '<div class="values"><table aria-label="'+name+' 的數值"><tbody>'+body+'</tbody></table></div>'+
    (at?'<small>'+(excerpt?'… ':'')+at+'</small>':'')+'</div>';
}
function mathLine(items) {
  let label='';
  if(typeof items[0]==='string' && items[0].length>10) {
    label='<h4>'+items[0]+'</h4>';
    items=items.slice(1);
  }
  return label+'<div class="equation">'+items.map(v=>typeof v==='string'?'<span class="op">'+v+'</span>':matrix(v)).join('')+'</div>';
}
function workbook(key, groups) {
  const box = $(key).querySelector('.workbook');
  box.innerHTML = '<div class="tools"><button aria-label="上一組算式">‹</button>'+
    '<select aria-label="'+$(key).dataset.name+'的算式"></select><button aria-label="下一組算式">›</button></div>'+
    '<div class="paper"></div><button class="continue"></button>';
  const select = box.querySelector('select');
  const [prev,next,more] = box.querySelectorAll('button');
  groups.forEach((g,i)=>select.add(new Option((i+1)+'/'+groups.length+'　'+g.title,i)));
  if(key==='input') select.selectedIndex=1;
  function render() {
    const i=select.selectedIndex;
    const g=groups[i];
    prev.disabled=i===0;
    next.disabled=i===groups.length-1;
    more.hidden=next.disabled;
    more.textContent=next.disabled?'':'下一組　'+groups[i+1].title+' →';
    box.querySelector('.paper').innerHTML='<h3>'+g.title+'</h3><p>'+g.hint+'</p>'+g.lines.map(mathLine).join('');
    box.querySelectorAll('.matrix').forEach(el=>{
      if(el.scrollWidth>el.clientWidth) el.tabIndex=0;
    });
    if(sections[active]?.id===key) draw();
  }
  select.onchange=render;
  prev.onclick=()=>{select.selectedIndex--;render();};
  next.onclick=()=>{select.selectedIndex++;render();};
  more.onclick=()=>{
    next.click();
    box.scrollIntoView({block:'start'});
    select.focus({preventScroll:true});
  };
  render();
  return render;
}

function court(f) {
  const buttons=[...document.querySelectorAll('[data-frame]')];
  function show(i) {
    buttons.forEach((b,j)=>b.setAttribute('aria-pressed',j===i));
    const [x,y]=f.centers[i];
    $('court').innerHTML=`<svg role="img" aria-label="第 ${i+1} 幀。放大觀察羽球與場線。" viewBox="0 0 512 288">
      <image href="${src('frame'+(i+1))}" width="512" height="288"/>
      <path d="M${x+15} ${y-15} L365 76 H386" stroke="#ffdb73" stroke-width="1.3" fill="none"/>
      <rect x="${x-15}" y="${y-15}" width="30" height="30" fill="none" stroke="#ffdb73" stroke-width="1.5"/>
      <svg x="386" y="21" width="104" height="104" viewBox="${x-15} ${y-15} 30 30" overflow="hidden">
        <image href="${src('frame'+(i+1))}" width="512" height="288" style="image-rendering:pixelated"/>
      </svg>
      <rect x="386" y="21" width="104" height="104" fill="none" stroke="#ffdb73" stroke-width="1.5"/>
      <text x="438" y="142" font-size="11" fill="white" text-anchor="middle">30 × 30 px</text>
    </svg>`;
  }
  buttons.forEach((b,i)=>b.onclick=()=>show(i));
  show(1);
}
function strip(items,label,extra='') {
  return '<figure><div class="strip '+extra+'">'+items.map(([id,text])=>
    '<div><img src="'+src(id)+'" alt="'+text+'" loading="lazy"><span>'+text+'</span></div>').join('')+
    '</div><figcaption>'+label+'</figcaption></figure>';
}
function pictures(scales,f) {
  $('features').innerHTML=strip(['64×288×512','128×144×256','256×72×128','512×36×64','512×18×32'].map(
    (size,i)=>['e'+(i+1),'E'+(i+1)+' · '+size]),'同一批次，同一通道。深藍接近 0，亮黃接近 '+fmt(scales.e1[1])+'。下方標示 C×H×W。','five');
  $('stages').innerHTML=strip([1,2,3,4].map(i=>['stage'+i,'第 '+i+' 階']),'第二幀的四張分數圖，使用相同色階，從 0 到 '+fmt(scales.stage4[1])+'。');
  $('attention').innerHTML=strip(f.attention.map((a,i)=>['gate'+(i+1),'第 '+(i+1)+' 階 · '+fmt(a.alpha[335])]),
    '每張 18×32 的圖加總為 1。圖下列出位置 335 的權重。若平均分配，每格只有 '+fmt(1/576)+'。');
  $('bands').innerHTML=['E4','E3','E2'].map((e,i)=>strip(['LL','LH','HL','HH'].map(
    t=>['g'+(i+1)+t,t+' · '+fmt(scales['g'+(i+1)+t][1])]),e+' 的第 1 通道。LL 由暗到亮，其餘三張藍色為負、紅色為正。數字是各圖色階的最大絕對值。')).join('');
}
function numeric(f,chapters) {
  const colors=f.colors;
  const l=colors.map(([b,g,r])=>(b+2*g+r)/1020);
  $('pixels').innerHTML=table(['畫面','(244,165) 的 BGR','除以 255 後'],colors.map((rgb,i)=>
    rows('第 '+(i+1)+' 幀',['<i class="swatch" style="background:rgb('+[...rgb].reverse().join(',')+')"></i>['+rgb.join(', ')+']',
      '['+rgb.map(n=>fmt(n/255)).join(', ')+']'])).join(''));
  $('resize-example').innerHTML='<div class="formula">原圖 x = (244 + 0.5) × 2.5 − 0.5 = 610.75<br>原圖 y = (165 + 0.5) × 2.5 − 0.5 = 413.25</div>';
  $('motion').innerHTML='<div class="formula">L [1 × 3] = ['+l.map(fmt).join(', ')+']<br>第二幀的差值 = '+fmt(l[1])+' − ('+fmt(l[0])+' + '+fmt(l[2])+') ÷ 2 = '+fmt(l[1]-(l[0]+l[2])/2)+'</div>';
  const blue=chapters.input[1].lines[1][2];
  $('window').innerHTML='<figure class="patch"><svg viewBox="0 0 170 120" role="img" aria-label="把第二幀的藍色通道放大，標出三乘三卷積窗口">'+
    '<svg width="120" height="120" viewBox="239.5 160.5 10 10" overflow="hidden"><image width="512" height="288" href="'+src('frame2')+'" style="image-rendering:pixelated"/></svg>'+
    '<path d="M42 42h36v36H42Z M54 42v36M66 42v36M42 54h36M42 66h36M78 60H165l-7 -6m7 6l-7 6" fill="none" stroke="#142e46" stroke-width="1.3"/></svg>'+
    matrix({...blue,name:'B 通道窗口'})+'<figcaption>第二幀中心附近的 3×3 窗口。中間那一格是 B = 205 ÷ 255。其餘八個通道取同樣位置。</figcaption></figure>';
  const a=f.attention[0];
  const mean=a.row.reduce((s,x)=>s+x,0)/a.row.length;
  $('score-row').innerHTML=matrix({name:'S[0,335,:]',shape:[1,46],v:[a.row]})+
    '<p>最大值 '+fmt(Math.max(...a.row))+'，平均值 '+fmt(mean)+'。兩者相加後除以 8 得到 '+fmt(a.scores[335])+'。沿全圖歸一化後，這格的權重是 '+fmt(a.alpha[335])+'。</p>';
  $('readout').innerHTML=strip([1,2,3].map(i=>['heat'+i,'第 '+i+' 幀 · '+fmt(f.probe.p[i-1])]),
    '三張熱圖的亮點沿著殺球方向移動。數字都讀取相同位置 (244,165)。','three')+
    '<div class="formula">第 2 幀　z = '+f.probe.weights.flatMap((w,j)=>w[1]?[w[1]+' × '+fmt(f.probe.row[j])]:[]).join(' + ')+
    ' + ('+f.probe.bias[1]+') ≈ '+fmt(f.probe.scores[1])+'<br>σ(z) ≈ '+fmt(f.probe.p[1])+'</div>';
  const colorsAt=['#ffdf61','#fff','#ffac61'];
  $('result').innerHTML=`<figure><svg role="img" aria-label="三幀預測球心疊在球場上，圓圈中心是預測位置" viewBox="0 0 512 288">
    <image href="${src('frame2')}" width="512" height="288"/>
    <polyline points="${f.detections.every(Boolean)?f.detections.map(d=>d.center.join(',')).join(' '):''}" stroke="#ffea93" stroke-dasharray="3 3" fill="none" stroke-width="1.4"/>
    ${f.detections.map((d,i)=>{if(!d) return ''; const [x,y]=d.center;return `<circle cx="${x}" cy="${y}" r="8" fill="none" stroke="${colorsAt[i]}" stroke-width="2"/>
      <text x="${x+13}" y="${y-8}" font-size="12" font-weight="bold" fill="${colorsAt[i]}">${i+1}</text>`}).join('')}
    </svg><figcaption>在第二幀上疊出三次預測。虛線連接三個球心，沒有推估中間的軌跡。</figcaption></figure>`+
    table(['幀','過門檻格數','框 [x,y,w,h]','球心','原圖座標','設定球心'],
      f.detections.map((d,i)=>rows(i+1,d?[d.count,'['+d.box+']','('+d.center+')','('+d.original+')','('+f.centers[i]+')']:[0,'—','未偵測到球','—','—'])).join(''));
}

async function init() {
  const response = await fetch(path+'trace.json');
  if(!response.ok) throw new Error('HTTP '+response.status);
  const {facts,chapters,scales}=await response.json();
  court(facts);
  const pages=Object.entries(chapters).map(([id,groups])=>workbook(id,groups));
  const refresh=()=>{numeric(facts,chapters);pictures(scales,facts);};
  refresh();
  $('digits').onchange=()=>{
    const anchor=sections[active];
    const top=anchor.getBoundingClientRect().top;
    pages.forEach(render=>render());
    refresh();
    window.scrollBy(0,anchor.getBoundingClientRect().top-top);
    follow();
  };
  $('status').hidden=true;
  navigation();
  document.body.dataset.ready='true';
}
init().catch(error=>{
  $('status').hidden=false;
  $('status').textContent='數值載入失敗。請重新整理網頁，再試一次。';
  console.error(error);
});
