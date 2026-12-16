import {rally} from './rally.js';
import {nycu} from './nycu.js';
import {tang} from './tang.js';
import {decode} from './decode.js';
import {mountBook} from './workbook.js';
import {figure} from './figures.js';
import {illustrations,fullSize,heatPrecision} from './visuals.js';

const {frames,background}=rally();
const a=nycu(frames,background), b=tang(frames.slice(1,4));
const results=[];
function centers(model,version,offset) {
  return model.heatmaps.map((map,i)=>{
    const {lines,point}=decode(map,version);
    results.push(...lines.map(l=>({...l,title:`全程第 ${i+offset} 幀 · ${l.title}`})));
    return point;
  });
}
illustrations(frames,a,b,centers(a,'a',1),centers(b,'b',2));
function updateNumbers(){
  const precision=Number(document.getElementById('precision').value);
  fullSize(frames[2],precision);
  heatPrecision(precision);
}
updateNumbers();

const get=id=>document.getElementById(id);
const sections=[...document.querySelectorAll('main section')];
const links=[...document.querySelectorAll('.chapters a')];
const books={}, jump=get('jump'), reveal=get('reveal');
const small=matchMedia('(max-width: 900px)');
const lineData={...a.book,...b.book,result:results};
let active='', stamp='', preferDetail=true;
for(const [i,s] of sections.entries()) {
  jump.add(new Option((i+1)+'　'+s.dataset.name,s.id));
  if(lineData[s.id]) books[s.id]=mountBook(s,lineData[s.id],setActive);
}
function setActive(id) {
  active=id;
  const n=books[id]?.index||0, key=id+'/'+n+'/'+preferDetail;
  if(key===stamp)return;
  stamp=key;
  const i=sections.indexOf(get(id));
  jump.value=id;
  get('prev').disabled=!i;
  get('next').disabled=i===sections.length-1;
  const chapter=id.startsWith('a-')?'a-input':id.startsWith('b-')?'b-input':id==='input'?'story':id;
  for(const link of links) {
    if(link.hash==='#'+chapter) link.setAttribute('aria-current','location');
    else link.removeAttribute('aria-current');
  }
  const {svg,caption,hasDetail}=figure(id,n,preferDetail);
  get('diagram').innerHTML=svg;
  get('caption').textContent=caption;
  get('mode').hidden=!hasDetail;
  get('mode').textContent=preferDetail?'看總圖':'看細圖';
}
function expand(show) {
  get('drawing').classList.toggle('open',show);
  reveal.setAttribute('aria-expanded',String(show));
  reveal.textContent=show?'收圖':'看圖';
}
reveal.onclick=()=>expand(!get('drawing').classList.contains('open'));
get('mode').onclick=()=>{preferDetail=!preferDetail;setActive(active);};
function navigate(id,line) {
  expand(false);
  if(location.hash!=='#'+id)history.pushState(null,'','#'+id);
  if(line!==undefined) books[id].go(Number(line));
  else get(id).scrollIntoView({block:'start'});
  setActive(id);
}
get('prev').onclick=()=>navigate(sections[jump.selectedIndex-1].id);
get('next').onclick=()=>navigate(sections[jump.selectedIndex+1].id);
jump.onchange=()=>navigate(jump.value);
get('diagram').addEventListener('click',e=>{
  const a=e.target.closest('a');
  if(!a||e.ctrlKey||e.metaKey)return;
  e.preventDefault();
  navigate(a.getAttribute('href').slice(1),a.dataset.line);
});
function track() {
  const y=(small.matches?document.querySelector('.pager'):document.querySelector('header')).getBoundingClientRect().bottom+58;
  const s=sections.findLast(section=>section.getBoundingClientRect().top<=y)||sections[0];
  books[s.id]?.track(y+38);
  setActive(s.id);
  get('progress').style.width=(scrollY/(document.documentElement.scrollHeight-innerHeight)*100)+'%';
}
get('precision').onchange=()=>{
  const section=get(active), current=books[active];
  const anchor=()=>current&&current.current().getBoundingClientRect().top<innerHeight?current.current():section;
  const prev=anchor(), top=prev.getBoundingClientRect().top;
  const keepLine=prev!==section;
  updateNumbers();
  Object.values(books).forEach(b=>b.render());
  scrollBy(0,(keepLine?current.current():section).getBoundingClientRect().top-top);
  track();
};
let waiting=false;
function schedule() {
  if(waiting)return;
  waiting=true;
  requestAnimationFrame(()=>{waiting=false;track();});
}
addEventListener('scroll',schedule,{passive:true});
addEventListener('resize',schedule);
addEventListener('hashchange',()=>expand(false));
addEventListener('keydown',e=>{if(e.key==='Escape')expand(false);});
if(location.hash) get(location.hash.slice(1))?.scrollIntoView();
track();
