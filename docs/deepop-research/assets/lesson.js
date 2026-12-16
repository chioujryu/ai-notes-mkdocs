import {events,route,mountStory} from './story.js';
import {figure,titles} from './figures.js';
import {forward,source,verifiedPlan} from './model.js';
import {temporal} from './temporal.js';
import {stepsFor,targetIndex,workbook,fmt} from './workbook.js';

const $=id=>document.getElementById(id);
const sections=Array.from(document.querySelectorAll('main section'));
const compact=matchMedia('(max-width: 920px)');
const pct=x=>(x*100).toFixed(2)+'%';
let branch='A', digits=4, current=-1, overview=false, traceKey='';
const pages={}, goals=document.querySelectorAll('[data-goal]');
const extract=forward('4B');
let selectedClip=extract;
const plans={A:verifiedPlan(extract.token,'A'),B:verifiedPlan(extract.token,'B')};
// Keep only seven feature rows. Recreate an individual trace when it is requested.
const hidden=events.map((_,i)=>(i===2?extract:forward('4B','A',i)).last[0]);
const proposal=temporal(hidden,events);
const heading=s=>s.dataset.name;
const clock=t=>[Math.floor(t/60),t%60].map(v=>String(v).padStart(2,'0')).join(':');
const escapeText=s=>s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');

function table(head,rows,caption){
  const row=(r,h)=>'<tr>'+r.map((v,i)=>h?'<th scope="col">'+v+'</th>':
    i?'<td>'+v+'</td>':'<th scope="row">'+v+'</th>').join('')+'</tr>';
  return `<div class="overflow" tabindex="0"><table><caption>${caption}</caption><thead>${row(head,true)}</thead><tbody>${rows.map(r=>row(r,false)).join('')}</tbody></table></div>`;
}
function showPrompt(model,id){
  const {prompt,ids}=source(model,branch);
  const open=$(id).querySelector('details')?.open;
  $(id).innerHTML=`<details ${open?'open':''}><summary>${model} 輸入　[1 × ${ids.length}]　查看提示與完整 ID</summary>
    <p>固定輸入，不套聊天模板。每個【】代表視覺開始、180 個占位符和視覺結束。影片占位符是 248057，圖片是 248056。</p>
    <pre>${escapeText(prompt)}</pre><p>input_ids　[1 × ${ids.length}]</p><pre tabindex="0" class="tokens">[${ids.join(', ')}]</pre></details>`;
}
function heat(rows,columns,id,caption){
  const color=v=>`<span class="tile" style="background:rgba(9,105,94,${Math.sqrt(v)});color:${v>.33?'white':'#132e45'}">${pct(v)}</span>`;
  $(id).innerHTML=table(['片段',...columns],rows.map((r,i)=>[events[i].id,...r.map(color)]),caption);
}
function bars(run,caption){
  const start=run.words.length-2;
  return `<figure class="bars"><figcaption>${caption}</figcaption>`+
    run.probs[0].slice(start).map((v,i)=>{
      const token=run.words[start+i];
      return `<div><b>${run===extract?token+' 分':'E0'+token}</b><span><i style="width:${v*100}%"></i></span><strong>${pct(v)}</strong></div>`;
    }).join('')+'</figure>';
}
function examples(){
  $('eventTable').innerHTML=table(['ID','原片時間','秒數','可觀察事件'],events.map(e=>[e.id,
    clock(e.start)+'–'+clock(e.end),e.end-e.start,e.title]),'七段候選素材　·　原片長度 08:40');
  $('swatches').innerHTML=extract.rgb.map((frame,i)=>`<figure><svg viewBox="0 0 160 80" role="img" aria-label="第 ${i+1} 幀教學色格">`+
    frame.flat().map((rgb,j)=>`<rect x="${j%4*40}" y="${Math.floor(j/4)*40}" width="40" height="40" fill="rgb(${rgb})" stroke="white"/>`).join('')+
    `</svg><figcaption>第 ${i+1} 幀　[2 × 4 × 3]</figcaption></figure>`).join('');
  showPrompt('4B','videoPrompt');
  $('score').innerHTML=bars(extract,'4B 小算例　·　限定 2 和 8');
  $('record').textContent=JSON.stringify(plans.A.record,null,2);
  const [a,b,sal]=proposal.bounds[2];
  $('limits').textContent=`例如 E03 的建議區間變成 [${fmt(194+a,4)}, ${fmt(199+b,4)}) 秒，顯著度為 ${fmt(sal,4)}。還得確認 S31 的尾音和翻牌動作有沒有被切掉。分鏡仍採用人工確認的 194 到 199 秒。`;
  const labels=['鋪陳','規則','轉折','細節','揭曉','反應','收尾'];
  heat(proposal.roles,labels,'roles','角色機率 [7 × 7]　·　顏色越深，比例越高');
  const row=proposal.roles[2], best=Math.max(...row);
  $('mistake').textContent=`E03 最像「${labels[row.indexOf(best)]}」的機率是 ${pct(best)}。編輯把它標為「轉折」，模型卻只給 ${pct(row[2])}。這組權重沒有訓練過，剛好提醒我們，算得出分數還得用標註來驗證。`;
  heat(proposal.probs,events.map(e=>e.id),'edges','接續機率 [7 × 7]　·　從左側片段接到上方片段');
  $('omit').onchange=()=>{
    $('verdict').textContent=$('omit').checked?'A 看過名牌，仍能理解。B 少了店名，沒辦法知道老闆為何驚訝。請補回揭曉台詞或清楚的名牌畫面。':'兩條路都能理解。A 等到了老闆的反應，B 也在 E06 聽到了答案。';
  };
  $('omit').onchange();
}
function showBranch(which){
  branch=which;
  goals.forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.goal===branch)));
  showPrompt('9B','planPrompt');
  const r=plans[branch];
  $('answers').innerHTML=bars(r,'9B 小算例　·　'+(branch==='A'?'先看名牌':'先聽評語'))+
    `<p>模型選了 <b>${r.token}</b>，接回 E0 就是 <b>E0${r.token}</b>。再查原片，取出${events[Number(r.token)-1].title}這一幕。</p><a href="#planner">回去切換目標 ↑</a>`;
  $('paths').innerHTML=table(['片段','原片','成片'],route(branch).map(e=>[e.id+' '+e.title,clock(e.start)+'–'+clock(e.end),clock(e.from)+'–'+clock(e.to)]),'目前的 '+branch+' 路　·　14 + 8 + 18 = 40 秒')+
    '<p>兩條合法路徑</p><div class="formula">'+proposal.routes.map((p,i)=>'AB'[i]+'　'+p.join(' → ')).join('<br>')+'</div>';
  pages.planner?.();
  pages.choice?.();
  if(current>=0)draw();
}

function keepPlace(action){
  const origin=sections[current];
  const y=origin.getBoundingClientRect().top;
  action();
  window.scrollBy(0,origin.getBoundingClientRect().top-y);
  follow();
}
function setUpCalculations(){
  const clip=document.querySelector('[data-calc="clip"]');
  const choose=document.createElement('select');
  choose.setAttribute('aria-label','選擇要核對的片段');
  choose.innerHTML=events.map(e=>`<option>${e.id}　${e.title}</option>`).join('');
  choose.selectedIndex=2;
  clip.before(choose);
  for(const el of document.querySelectorAll('[data-calc]')){
    const key=el.dataset.calc;
    const groups=()=>stepsFor(key,key==='clip'?selectedClip:extract,plans[branch],proposal);
    pages[key]=workbook(el,groups,()=>digits,()=>{follow();draw();});
  }
  choose.onchange=()=>{
    selectedClip=choose.selectedIndex===2?extract:forward('4B','A',choose.selectedIndex);
    pages.clip();
    draw();
  };
  $('digits').onchange=()=>keepPlace(()=>{
    digits=Number($('digits').value);
    Object.values(pages).forEach(paint=>paint());
  });
  goals.forEach(b=>b.onclick=()=>showBranch(b.dataset.goal));
}
function toggleDrawing(on){
  $('drawing').classList.toggle('open',on);
  $('reveal').setAttribute('aria-expanded',String(on));
  $('reveal').textContent=on?'收圖':'看圖';
}
function currentBook(){
  const step=sections[current];
  return step.querySelector(traceKey&&step.id==='feature'?'[data-calc="clip"]':'[data-calc]');
}
function draw(){
  const step=sections[current], nested=traceKey&&!overview;
  const active=nested?traceKey:step.id;
  const target=$(active);
  const name=overview?'overview':target.dataset.fig||'overview';
  const layer=Number(currentBook()?.dataset.layer)||4;
  const graphic=figure(name,active,branch,nested&&step.id==='planner',layer);
  $('diagram').innerHTML=graphic;
  $('caption').textContent=(nested?(step.id==='planner'?'9B · ':'4B · '):'')+titles[name];
  $('overview').hidden=!step.dataset.fig&&!traceKey;
  $('overview').textContent=overview?'看細節':'看總圖';
  const steps=[['輸入','story problem timeline'],['視覺','pixels patch vit merge fusion'],
    ['解碼','delta memory gated ffn evidence'],['編排','planner choice'],
    ['時序','feature encoder boundary role compatibility'],['輸出','search validation data metrics refs']];
  $('mini').innerHTML=steps.map(([label,keys])=>'<span'+(keys.split(' ').includes(active)?' aria-current="step"':'')+'>'+label+'</span>').join('<i>→</i>');
}
function follow(){
  const top=document.querySelector('header').offsetHeight+(compact.matches?document.querySelector('aside').offsetHeight:0)+45;
  const end=window.scrollY+innerHeight>=document.documentElement.scrollHeight-2;
  const i=end?sections.length-1:Math.max(0,sections.findLastIndex(s=>s.getBoundingClientRect().top<=top));
  const section=sections[i];
  const el=section.querySelector('[data-calc="planner"],details[open] [data-calc="clip"]');
  let nested='';
  if(el&&el.getBoundingClientRect().top<innerHeight*.55&&el.getBoundingClientRect().bottom>top){
    nested=el.dataset.stage;
    if(nested==='output')nested='evidence';
  }
  if(i===current&&traceKey===nested)return;
  traceKey=nested;
  if(i!==current)overview=false;
  current=i;
  $('jump').selectedIndex=i;
  $('back').disabled=i===0;
  $('next').disabled=i===sections.length-1;
  $('progress').style.transform='scaleX('+i/(sections.length-1)+')';
  draw();
}
function jump(i){
  if(!sections[i])return;
  toggleDrawing(false);
  const section=sections[i];
  if(location.hash!=='#'+section.id)location.hash=section.id;
  section.scrollIntoView({block:'start'});
  follow();
}
function navigation(){
  $('jump').innerHTML=sections.map((s,i)=>`<option>${i?String(i).padStart(2,'0'):'開場'}　${heading(s)}</option>`).join('');
  $('jump').onchange=e=>jump(e.target.selectedIndex);
  $('back').onclick=()=>jump(current-1);
  $('next').onclick=()=>jump(current+1);
  $('reveal').onclick=()=>toggleDrawing(!$('drawing').classList.contains('open'));
  $('overview').onclick=()=>{overview=!overview;draw();};
  $('diagram').onclick=e=>{
    const a=e.target.closest('a[data-target]');
    if(!a)return;
    e.preventDefault();
    const to=a.dataset.target;
    const layer=Number(currentBook()?.dataset.layer);
    if(traceKey&&!overview){
      const key=sections[current].id==='planner'?'planner':'clip';
      const select=sections[current].querySelector('[data-calc="'+key+'"] .group');
      const grouped=stepsFor(key,selectedClip,plans[branch],proposal);
      const i=targetIndex(grouped,to,layer);
      if(select&&i>=0){
        if(to!==traceKey){select.selectedIndex=i;select.dispatchEvent(new Event('change'));}
        toggleDrawing(false);
        select.closest('[data-calc]').scrollIntoView();
        return;
      }
    }
    if(!overview&&['ffn','gated','memory','delta'].includes(to)&&to!==sections[current].id){
      const select=$(to).querySelector('.group');
      const groups=stepsFor(to,extract,plans[branch],proposal);
      const index=targetIndex(groups,to,layer);
      if(index>=0&&index!==select.selectedIndex){
        select.selectedIndex=index;
        select.dispatchEvent(new Event('change'));
      }
    }
    jump(sections.findIndex(s=>s.id===to));
  };
  document.addEventListener('keydown',e=>{if(e.key==='Escape')toggleDrawing(false);});
  window.addEventListener('scroll',follow,{passive:true});
  window.addEventListener('resize',follow);
  document.addEventListener('toggle',follow,true);
  const hash=sections.findIndex(s=>'#'+s.id===location.hash);
  if(hash>=0)jump(hash);
  follow();
}
mountStory($('player'),showBranch);
examples();
showBranch('A');
setUpCalculations();
navigation();
