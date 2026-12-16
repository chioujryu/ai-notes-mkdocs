import {sigmoid,mm} from '../../../../javascripts/lesson-math.js';

const get=id=>document.getElementById(id);
const rgb=p=>`rgb(${p.join(',')})`;
function heat(p) {
  const colors=[[20,43,73],[28,115,143],[66,185,163],[255,221,113]];
  const k=Math.min(2,Math.floor(p*3));
  return rgb(colors[k].map((v,i)=>Math.round(v+(colors[k+1][i]-v)*(p*3-k))));
}

function tile(map,title,mark=false) {
  const cells=map.flatMap((row,y)=>row.map((p,x)=>{
    const color=Array.isArray(p)?rgb(p):heat(p);
    const tip=Array.isArray(p)?'<title>('+x+', '+y+')　'+p.join(', ')+'</title>':
      '<title data-value="'+p+'" data-at="('+x+', '+y+')　"></title>';
    return `<rect x="${x}" y="${y}" width="1" height="1" fill="${color}">${tip}</rect>`;
  }));
  return `<svg role="img" aria-label="${title}" viewBox="0 0 8 8">
    <g stroke="#ffffff" stroke-opacity=".23" stroke-width=".035">${cells.join('')}</g>
    ${mark?'<rect x="3" y="3" width="1" height="1" fill="none" stroke="#ffcf65" stroke-width=".15"/>':''}</svg>`;
}

// The court gives context. The teaching tensor is the enlarged 8×8 crop below it.
function court(active) {
  const xy=[[105,202],[190,156],[279,115],[375,83],[472,62]];
  const [x,y]=xy[active];
  return `<svg viewBox="0 0 620 268" role="img" aria-label="模擬殺球軌跡，羽球由近場左側飛向遠場右側，目前是第 ${active+1} 幀">
    <defs>
      <linearGradient id="floor" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#125953"/><stop offset="1" stop-color="#258471"/></linearGradient>
      <pattern id="mesh" width="5" height="5" patternUnits="userSpaceOnUse"><path d="M0 5V0H5" fill="none" stroke="#d1ece9" stroke-width=".75"/></pattern>
    </defs>
    <rect width="620" height="268" fill="#113f45"/>
    <path d="M94 19H526L605 248H15Z" fill="url(#floor)"/>
    <g fill="none" stroke="#dbf0df" stroke-width="1.75">
      <path d="M94 19H526L605 248H15ZM122 19 52 248M498 19l70 229M310 19V92M310 164V248M88 36H532M69 92H551M44 164H576M24 222H596"/>
    </g>
    <path d="M56 133H564" stroke="#072f39" stroke-width="4" opacity=".28"/>
    <path d="M53 106Q310 116 567 106V133Q310 143 53 133Z" fill="url(#mesh)"/>
    <path d="M53 106Q310 116 567 106" fill="none" stroke="#fff" stroke-width="3"/>
    <path d="M53 104V141M567 104V141" stroke="#112f41" stroke-width="5"/>
    <polyline points="${xy.map(p=>p.join(',')).join(' ')}" fill="none" stroke="#ffe093" stroke-width="2.4" stroke-dasharray="6 5"/>
    ${xy.map(([cx,cy],i)=>`<circle cx="${cx}" cy="${cy}" r="5" fill="${i===active?'#ffca5d':'white'}" stroke="#184e50" stroke-width="1.6"/>
      <text x="${cx}" y="${cy-24}" text-anchor="middle" font-size="16" fill="#fff" font-weight="600" stroke="#175852" stroke-width="4" paint-order="stroke">${i+1}</text>`).join('')}
    <g transform="translate(${x} ${y}) rotate(-24)">
      <circle r="18" fill="#154954" stroke="#ffd577" stroke-width="2.5"/>
      <path d="M4 -4L-11 -8L-11 8L4 4Z" fill="#fff"/>
      <path d="M-7 -7V7M-11 0H2M-11 -4L2 -2M-11 4L2 2" stroke="#74989c" fill="none"/>
      <path d="M5 -4H7A4 4 0 0 1 7 4H5Z" fill="#ffc15f"/>
    </g>
    <text x="591" y="27" text-anchor="end" fill="#fff" font-size="14">示意</text>
  </svg>`;
}

function sequence(frames) {
  const labels=['球剛離開拍面。','往右上移動，舊位置變暗。','右下角被遮住一部分。','球離開了 (3, 3)。','白線還在原處，球已到右上方。'];
  const buttons=frames.map((_,i)=>{
    const b=document.createElement('button');
    b.textContent='第 '+(i+1)+' 幀';
    b.onclick=()=>show(i);
    get('frames').append(b);
    return b;
  });
  function show(i) {
    get('court').innerHTML=court(i);
    buttons.forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));
    get('frameText').textContent=`第 ${i+1} 幀　${Math.round(i/30*1000)} ms　${labels[i]}`;
  }
  show(2);
  strip('crop',frames,frames.map((_,i)=>'第 '+(i+1)+' 幀'),true);
}

export function fullSize(frame,digits) {
  const fmt=n=>typeof n==='number'?Number(n.toFixed(digits)):n;
  const show=(name,shape,rows)=>{
    const width=Math.max(...rows.flat().map(n=>String(fmt(n)).length));
    const values=rows.map(row=>row.map(n=>String(fmt(n)).padStart(width)).join('  ')).join('\n');
    return '<div class="matrix"><div class="matrix-body"><pre>'+values+'</pre></div><div class="matlabel">'+name+' <b>['+shape+']</b></div></div>';
  };
  const red=frame.slice(2,5).map(row=>['…',...row.slice(2,5).map(p=>p[0]),'…']);
  const edge=['⋱','⋮','⋮','⋮','⋱'];
  get('fullRed').innerHTML=show('R（除以 255 前）','288×512',[edge,...red,edge]);
  const rgb=frame[3].slice(2,5).map(p=>p.map(c=>c/255)),w=[[.299],[.587],[.114]];
  const excerpt=x=>[Array(x[0].length).fill('⋮'),...x,Array(x[0].length).fill('⋮')];
  get('fullRGB').innerHTML=show('RGB','147456×3',excerpt(rgb))+'<span>·</span>'+
    show('W','3×1',w)+'<span>=</span>'+show('Y','147456×1',excerpt(mm(rgb,w)));
}

function strip(id,maps,names,crop=false) {
  get(id).innerHTML=`<figure><div class="strip" style="--count:${maps.length}">${maps.map((m,i)=>
    `<div>${tile(m,names[i],true)}<b>${names[i]}</b>${crop?'<span>'+m[3][3].join(' ')+'</span>':'<span data-value="'+m[3][3]+'"></span>'}</div>`
  ).join('')}</div><figcaption>${crop?'黃框是 (3, 3)，下方列出它的 RGB。每張都是 8×8 的手算區域。':'黃框下的數字是 (3, 3) 的值。'}${crop?'':'<span class="scale">0 <i></i> 1</span>'}</figcaption></figure>`;
}

export function heatPrecision(digits){
  for(const cell of document.querySelectorAll('.strip [data-value]')) {
    cell.textContent=(cell.dataset.at||'')+Number(cell.dataset.value).toFixed(digits);
  }
}

function trajectory(a,b) {
  const path=(points,color,symbol)=>`<polyline points="${points.map(p=>p.join(',')).join(' ')}" stroke="${color}" stroke-width=".07" fill="none"/>`+
    points.map(([x,y])=>symbol==='circle'?`<circle cx="${x}" cy="${y}" r=".13" fill="white" stroke="${color}" stroke-width=".09"/>`:
      `<rect x="${x-.13}" y="${y-.13}" width=".26" height=".26" fill="white" stroke="${color}" stroke-width=".09"/>`).join('');
  const ticks=Array.from({length:8},(_,i)=>`<path d="M${i} 0V7M0 ${i}H7" stroke="#bbcdd7" stroke-width=".015"/>
    <text x="-0.52" y="${i+.14}">${i}</text><text x="${i}" y="-.45">${i}</text>`).join('');
  return `<figure class="trajectory">
    <svg viewBox="-1 -1.1 8.7 8.8" role="img" aria-label="兩種球心畫法，底色為第三幀的共同遮罩">
      <rect x="2.5" y="2.5" width="2" height="2" fill="#ffe8bd"/>
      <g font-size=".38" text-anchor="middle" fill="#436079">${ticks}</g>
      ${path(a,'#154f9d','circle')}${path(b,'#ac4609','square')}
    </svg>
    <div>${[a,b].map((points,i)=>`<b>${i?'Tang · 方點':'Chang · 圓點'}</b><p>${points.map(p=>'('+p.join(', ')+')').join(' → ')}</p>`).join('')}
      <figcaption>底色是第三幀的 2×2 亮區。橫軸 x，縱軸 y，單位是手算格。</figcaption></div>
  </figure>`;
}

export function illustrations(frames,a,b,pointsA,pointsB) {
  sequence(frames);
  const diff=a.book['a-motion'].at(-1).items.at(-1)[1];
  const gate=a.book['a-gate'][2].items.at(-1)[1];
  strip('motion',[diff,gate,a.motion],['平均幀差 D','開關 g','提示 M']);
  strip('polarity',b.polarity,['前→中 亮','前→中 暗','中→後 亮','中→後 暗']);
  strip('heatA',a.heatmaps,frames.map((_,i)=>'第 '+(i+1)+' 幀'));
  strip('heatB',[b.draft[2].map(row=>row.map(sigmoid)),b.heatmaps[2],b.heatmaps[1]],['後幀草稿 σ','後幀修正後','中幀修正後']);
  get('track').innerHTML=trajectory(pointsA,pointsB);
  strip('contrast',[a.heatmaps[2],b.heatmaps[1]],['Chang · 第三幀','Tang · 中間幀']);
}
