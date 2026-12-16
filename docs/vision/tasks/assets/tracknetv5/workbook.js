// The workbook only formats numbers. No rounded value re-enters a computation.
function matrix([name,m],digits) {
  const rows=m.length, cols=m[0].length;
  const cell=n=>{
    const value=Number(n.toFixed(digits));
    if(value===0 && n!==0) return n.toExponential(2);
    return String(value);
  };
  const formatted=m.map(row=>row.map(cell));
  const width=m[0].map((_,j)=>Math.max(...formatted.map(row=>row[j].length)));
  const body=formatted.map((row,i)=>{
    const values=row.map((n,j)=>n.padStart(width[j])).join('  ');
    return rows===64&&i===27?'<mark>'+values+'</mark>':values;
  }).join('\n');
  const scroll=rows>10||body.split('\n')[0].length>31;
  return `<div class="matrix">
    <div class="matrix-body"${scroll?' tabindex="0" role="region" aria-label="'+name+'，可捲動"':''}><pre>${body}</pre></div>
    <div class="matlabel">${name} <b>[${rows}×${cols}]</b>${rows===64?'<small>第 28 列 · (3, 3)</small>':''}</div></div>`;
}

export function lineHTML(line,n,digits) {
  const pieces=line.items.map(item=>Array.isArray(item)?matrix(item,digits):
    item==='↵'?'</div><div class="equation">':`<span class="operator">${item}</span>`);
  return `<article data-n="${n}">
    <h4>${n+1}　${line.title}</h4>
    <div class="real">原尺寸　${line.real}</div>
    <p>${line.rule}</p>
    <div class="equation">${pieces.join('')}</div>
  </article>`;
}

export function mountBook(section,lines,onChange) {
  let index=0, all=false;
  const root=document.createElement('div');
  root.className='workbook';
  root.innerHTML=`<div class="controls">
    <span class="counter"></span>
    <select aria-label="${section.dataset.name} 算式">${lines.map((l,i)=>`<option value="${i}">${i+1}　${l.title}</option>`).join('')}</select>
    <button class="toggle" aria-expanded="false">全部展開</button>
  </div><div class="calcs"></div>
  <div class="stepper"><button>上一式</button><span>手算矩陣 · 列 × 欄</span><button>下一式</button></div>`;
  section.append(root);
  const select=root.querySelector('select'), toggle=root.querySelector('.toggle');
  const [prev,next]=root.querySelectorAll('.stepper button');
  const calcs=root.querySelector('.calcs'), counter=root.querySelector('.counter');
  const digits=()=>Number(document.getElementById('precision').value);

  function sync() {
    select.selectedIndex=index;
    counter.textContent=`${index+1} / ${lines.length}`;
    prev.disabled=index===0;
    next.disabled=index===lines.length-1;
    toggle.textContent=all?'收合':'全部展開';
    toggle.setAttribute('aria-expanded',String(all));
  }
  function render() {
    sync();
    root.classList.toggle('open',all);
    calcs.innerHTML=all?lines.map((l,i)=>lineHTML(l,i,digits())).join(''):lineHTML(lines[index],index,digits());
  }
  function current(){
    return all?calcs.children[index]:calcs.firstElementChild;
  }
  function go(n) {
    index=n;
    if(all) sync(); else render();
    (all?current():root).scrollIntoView({block:'start'});
    onChange(section.id);
  }
  toggle.onclick=()=>{all=!all;render();(all?current():root).scrollIntoView();onChange(section.id);};
  select.onchange=()=>go(select.selectedIndex);
  prev.onclick=()=>go(index-1);
  next.onclick=()=>go(index+1);
  render();
  return {
    go,render,current,
    get index(){return index;},
    track(y) {
      if(!all)return;
      let n=0;
      for(const el of calcs.children) {
        if(el.getBoundingClientRect().top>y) break;
        n++;
      }
      n=Math.max(0,n-1);
      if(index!==n){index=n;sync();}
    }
  };
}
