// Both clocks use seconds, with an exclusive end. Pausing to choose does not
// contribute any time to the cut.
export const events = [
  { id:'E01', start:18,  end:23,  title:'店主自信', line:'「我家的可頌，我咬一口就知道。」', note:'這家麵包店的老闆每天都在摺奶油、擀麵糰。蒙住眼睛，他還認得出自己的手藝嗎？' },
  { id:'E02', start:42,  end:46,  title:'盲測規則', line:'「三家店，一家是你自己的。」', note:'主持人端出三盤可頌，先把店名藏起來。老闆只能靠味道打分數。' },
  { id:'E03', start:194, end:199, title:'打兩分', line:'「三號？十分裡面，我只給兩分。」', note:'老闆還戴著眼罩。揭曉前，你想先看什麼？' },
  { id:'E04', start:200, end:208, title:'批評奶油味', line:'「奶油味太重，我店裡絕對不會這樣做。」', note:'你聽到了他扣分的理由，卻還沒看到名牌。他這麼肯定，真的認得出來嗎？' },
  { id:'E05', start:302, end:310, title:'翻名牌', line:'3 號，竟然是他自己做的。', note:'工作人員把名牌翻向鏡頭。你比老闆早一步知道答案，他摘下眼罩會怎麼說？' },
  { id:'E06', start:400, end:412, title:'店主揭曉', line:'「等一下，三號是我家的？我剛剛給自己兩分？」' },
  { id:'E07', start:432, end:438, title:'再吃一口', line:'「先別收，我再吃一口。」', note:'他伸手把 3 號拿回來。回想剛才那句「三號是我家的？」如果只留表情，哪一路的觀眾會看不懂？' },
];

export function route(choice) {
  if (choice !== 'A' && choice !== 'B') throw new RangeError('請選 A 或 B');
  let time = 0;
  return events.filter(e => e.id !== (choice === 'A' ? 'E04' : 'E05')).map(clip => {
    const from = time;
    time += clip.end - clip.start;
    return {...clip, from, to:time};
  });
}

// Each pastry is drawn in layers, from the tips to the folded centre.
const pastry = `<g stroke="#823f1c" stroke-width="2.5" stroke-linejoin="round">
  <path fill="#c56321" d="M-74 8Q-75-28-35-39Q0-53 35-39Q75-28 74 8Q77 22 60 14Q41-6 0-4Q-41-6-60 14Q-77 22-74 8Z"/>
  <path fill="#f49b36" d="M-72 9Q-78-20-57-27L-45-19Q-54 2-68 12Z M72 9Q78-20 57-27L45-19Q54 2 68 12Z"/>
  <path fill="#ffba4c" d="M-63-26Q-51-43-29-39L-22-8L-50 4Q-50-14-63-26Z M63-26Q51-43 29-39L22-8L50 4Q50-14 63-26Z"/>
  <path fill="#e67d21" d="M-48-38Q-32-55-12-46L-11-5L-31 2Q-28-26-48-38Z M48-38Q32-55 12-46L11-5L31 2Q28-26 48-38Z"/>
  <path fill="#ffb744" d="M-29-47Q-4-62 29-47Q15-21 17-1Q-2 5-17-1Q-15-21-29-47Z"/>
  <path fill="#bd501e" stroke="none" d="M-21-28Q-6-37 21-29L17-14Q0-20-16-14Z"/>
  <path d="M-20-44Q-5-51 16-46M-11-24Q-4-27 8-25M-56-24Q-53-20-51-13M41-34Q36-29 34-24" stroke="#ffe193" stroke-width="5" fill="none" stroke-linecap="round"/>
</g>`;

function plate(n) {
  return `<g transform="translate(${100+(n-1)*200} 328)">
    <ellipse cx="3" cy="18" rx="87" ry="19" fill="#a5582f" opacity=".55"/>
    <ellipse cy="7" rx="87" ry="21" fill="#cdded7" stroke="#415560" stroke-width="2"/>
    <ellipse cy="2" rx="89" ry="21" fill="#ffffef" stroke="#415560" stroke-width="2"/>
    <ellipse cy="4" rx="73" ry="14" fill="#e8e1c7"/>
    <g transform="scale(.9)">${pastry}</g>
    <path d="M-16 20h32l6 33h-44Z" stroke="#603525" stroke-width="2" fill="${n===3?'#ac411b':'#fff5d4'}"/>
    <text y="46" text-anchor="middle" fill="${n===3?'#fff':'#613221'}" font-size="25" font-weight="bold">${n}</text>
  </g>`;
}

function shop() {
  const loaf = `<g fill="#e6a34a" stroke="#905b32" stroke-width="2">
    <rect x="-13" y="-108" width="26" height="118" rx="13"/>
    <path d="M-7-81l14-10m-14 29 14-10m-14 29 14-10" stroke="#ffe3a2" stroke-width="5" stroke-linecap="round"/>
  </g>`;
  return `<path fill="#bcded1" d="M0 0h600v390H0z"/>
    <path fill="#cee9dc" d="M0 175L264 0h136L0 272Z"/>
    <g fill="none" stroke="#74a89d" opacity=".7" stroke-width="2">
      <path d="M0 144h600M0 190h600M0 236h600M0 282h600"/>
      <path d="M58 144v46m93-46v46m285-46v46m93-46v46M11 190v46m93-46v46m285-46v46m93-46v46m93-46v46M58 236v46m93-46v46m285-46v46m93-46v46"/>
    </g>
    <path fill="#387d77" d="M405 297V105a120 120 0 01240 0v192Z"/>
    <path fill="#fff1bd" d="M419 297V108a106 106 0 01212 0v189Z"/>
    <path fill="#ffc56b" d="M537 11a91 91 0 0175 50v49h-75Z"/>
    <path fill="#80b9a2" d="M420 240l146-95 52 44v105H420Z"/>
    <path stroke="#387d77" stroke-width="9" fill="none" d="M526 0v293M414 107h186M414 204h186"/>
    <path d="M0 258h189v19H0z" fill="#bb673b"/><path d="M0 257h189" stroke="#844423" stroke-width="4"/>
    <g transform="translate(63 202) rotate(-24)">${loaf}</g>
    <g transform="translate(77 188) rotate(-6)">${loaf}</g>
    <g transform="translate(97 199) rotate(20)">${loaf}</g>
    <path d="M10 183h130l-13 65q-1 8-9 8H32q-10 0-11-8Z" fill="#ae653b" stroke="#75422c" stroke-width="3"/>
    <path d="M19 209h112M20 226h106M25 243h97" stroke="#ffd787" stroke-width="9" stroke-dasharray="15 4"/>
    <rect x="5" y="177" width="141" height="18" rx="5" fill="#f2b96d" stroke="#75422c" stroke-width="3"/>
    <path d="M75 0v28" stroke="#1d4652" stroke-width="6"/>
    <ellipse cx="75" cy="57" rx="20" ry="16" fill="#ffeb9b"/>
    <path d="M25 58Q45 21 62 24v-9h26v9q22 0 37 34Z" fill="#264b54"/>`;
}

function baker(id) {
  const blind = !['E01','E06','E07'].includes(id);
  const eyes = blind ? `<path d="M-66 114Q-83 97-103 109l19 16-21 21q28 6 44-11" fill="#132e45"/>
    <path d="M-74 102Q-20 89 74 101L70 137Q44 145 5 139Q-38 146-72 136Z" fill="#132e45"/>
    <path d="M-61 113Q-25 104 3 110" fill="none" stroke="#385974" stroke-width="5" stroke-linecap="round"/>`
    : `<g stroke="#452e2b" fill="#452e2b"><path d="M-40 105q10-9 23-5M24 100q14-3 23 6" fill="none" stroke-width="6" stroke-linecap="round"/>
      <ellipse cx="-24" cy="123" rx="6" ry="9"/><ellipse cx="36" cy="123" rx="6" ry="9"/></g>`;
  return `<g transform="translate(252 0)" stroke-linejoin="round">
    <g stroke="#263946" stroke-width="3">
      <path d="M-130 311Q-124 231-76 218L-38 202h77l55 24q25 13 38 85Z" fill="#fffbee"/>
      <path d="M-82 223l-15 85H93l-9-84-18-7-1 31H-57l-5-33Z" fill="#12695f"/>
      <path d="M-34 178h74v34l-36 29-40-28Z" fill="#e99564"/>
      <path d="M-37 199l-16 11 21 30 33-8 36 8 20-28-16-14-38 32Z" fill="#fff8e7"/>
      <circle cx="-67" cy="257" r="5" fill="#f1b349"/><circle cx="76" cy="257" r="5" fill="#f1b349"/>
    </g>
    <g transform="rotate(${id==='E03'?-7:id==='E06'?6:0} 0 120)">
      <path d="M-69 142Q-95 106-76 89q-8-22 15-28h120q30 5 21 27 18 19-8 51" fill="#422d28"/>
      <g fill="#f5b379" stroke="#693b2c" stroke-width="3">
        <ellipse cx="-68" cy="139" rx="18" ry="21"/><ellipse cx="69" cy="139" rx="18" ry="21"/>
        <path d="M-63 88q-13 119 67 118 78-1 62-120Q11 51-63 88Z"/>
      </g>
      <path d="M-45 86q-1 23-21 27l-2-32 135-4-1 36q-16-8-14-30Z" fill="#422d28"/>
      <path fill="#fffef5" stroke="#293f4b" stroke-width="3" d="M-66 86l-2-24C-115 34-72 0-36 17-14-5 21 0 38 18 82-1 109 36 69 63l-1 25Q3 77-66 86Z"/>
      <path d="M-67 65Q-4 53 69 66M-35 26l7 25M34 26l-6 25" stroke="#bed3c9" stroke-width="5" fill="none" stroke-linecap="round"/>
      ${eyes}
      <ellipse cx="-46" cy="149" rx="13" ry="7" fill="#e68161"/><ellipse cx="48" cy="149" rx="13" ry="7" fill="#e68161"/>
      <path d="M7 123Q5 134 16 141q4 7-9 7" fill="#f5a168" stroke="#9c4b30" stroke-width="3" stroke-linecap="round"/>
      <path d="M5 157Q-15 140-37 169-13 174 5 161 27 173 47 165 23 141 5 157Z" fill="#452e2b"/>
      ${id==='E06'?'<ellipse cx="5" cy="180" rx="10" ry="11" fill="#70382c"/>':'<path d="M-7 179q12 '+(id==='E03'||id==='E04'?-6:9)+' 25-1" stroke="#743728" stroke-width="4" stroke-linecap="round" fill="none"/>'}
    </g>
    ${id==='E07'?'<g transform="translate(74 218) scale(.83)">'+pastry+'</g>':''}
  </g>`;
}

function scene(clip) {
  const sign = {
    E01:['店主挑戰','盲測'], E02:['可頌盲測','1  2  3'], E03:['3 號得分','2 / 10'],
    E04:['扣分原因','奶油太重'], E05:['3 號來自','自家店'], E06:['揭曉','我家？'], E07:['最後一口','再試試'],
  }[clip.id];
  const width = clip.id === 'E03' ? 52 : 36;
  return `<svg viewBox="0 0 600 390" role="img" aria-label="${clip.title}，${sign.join(' ')}">
    ${shop()}${baker(clip.id)}
    <g transform="translate(460 150) rotate(6)">
      <rect x="-9" y="49" width="18" height="110" rx="5" fill="#dd9c52" stroke="#6b3e2c" stroke-width="3"/>
      <rect x="-92" y="-69" width="184" height="138" rx="9" fill="#ffefc6" stroke="#263946" stroke-width="4"/>
      <rect x="-83" y="-60" width="166" height="120" rx="5" fill="none" stroke="#ba7743" stroke-width="2"/>
      <text text-anchor="middle" y="-20" fill="#432f23" font-size="24" font-weight="700">${sign[0]}</text>
      <text text-anchor="middle" y="36" fill="#a73b16" font-size="${width}" font-weight="800">${sign[1]}</text>
      <path d="M-50 153l8-59Q-33 73-7 81l23 4q13 3 8 17 8 8-1 19 4 11-7 15-6 18-35 15l-15 17" fill="#efaa70" stroke="#693b2c" stroke-width="3"/>
      <path d="M-2 99l26 3M-3 117l26 4M-8 133l23 3" stroke="#ae633f" stroke-width="3" stroke-linecap="round"/>
    </g>
    <path d="M0 289h600v101H0z" fill="#eab576"/><path d="M0 289h600" stroke="#72422d" stroke-width="4"/>
    <path d="M0 317h600M0 366h600" stroke="#cc8b50" stroke-width="2"/>
    ${plate(1)}${plate(2)}${clip.id==='E07'?'':plate(3)}
  </svg>`;
}

const styles = `
.storyboard {container-type:inline-size; color:var(--ink); font-variant-numeric:tabular-nums; border:1px solid var(--line); border-radius:10px; overflow:hidden; background:white}
.storyboard .frames {display:grid; grid-template-columns:56% 44%; background:#f7f8f4}
.storyboard .cut {align-self:stretch; display:grid; align-items:center; background:#bcded1}
.storyboard .cut svg {display:block; width:100%; height:auto}
.storyboard .script {display:flex; flex-flow:column; justify-content:center; padding:clamp(18px,3.1cqw,34px); gap:12px; line-height:1.6}
.storyboard .clock {font-size:14px; color:#44616d; font-weight:600; display:flex; justify-content:space-between; gap:4px 15px; flex-wrap:wrap}
.storyboard .quote {margin:0; font-size:clamp(21px,2.45cqw,27px); font-weight:750; line-height:1.45; text-wrap:pretty; color:var(--ink)}
.storyboard .note {font-size:16px; line-height:1.65; margin:0; color:#365368}
.storyboard .moves {display:grid; gap:9px; margin-top:4px}
.storyboard button {background:white; color:#254665; font:inherit; font-size:16px; font-weight:650; line-height:1.4; min-height:44px; cursor:pointer; text-align:left; border:1px solid #9fb0b8; border-radius:6px; padding:10px 14px; display:flex; align-items:center; gap:14px}
.storyboard button[data-move="A"],.storyboard button[data-move="next"] {color:white; background:var(--teal); border-color:var(--teal)}
.storyboard button[data-move="B"] {color:white; background:var(--blue); border-color:var(--blue)}
.storyboard button b {font-size:18px; padding-right:12px; border-right:1px solid #ffffff70; font-family:Georgia,serif}
.storyboard button svg {margin-left:auto; width:19px; flex:none}
.storyboard button:hover:not(:disabled) {filter:brightness(.91); text-decoration:underline; text-underline-offset:4px}
.storyboard button:focus-visible {outline:3px solid #b7390a; outline-offset:2px; z-index:1}
.storyboard .track {display:grid; grid-template-columns:repeat(6,1fr); padding:8px 14px 10px; gap:5px}
.storyboard .track button {display:block; min-width:0; font-size:14px; text-align:center; padding:8px 0 3px; border:0; border-radius:0; position:relative}
.storyboard .track button:before {content:""; display:block; height:4px; background:#cbd8df; margin:0 0 7px}
.storyboard .track button.played:before {background:#197166}
.storyboard .track button[aria-current] {color:#9b390f}
.storyboard .track button[aria-current]:before {background:#c24d1c}
.storyboard .track button:disabled {cursor:default; color:#576971; opacity:1}
.storyboard .track small {display:block; font-size:13px; font-weight:400}
.storyboard .compare {padding:12px 20px; background:#f1f6f7; font-size:16px; line-height:1.6}
.storyboard .compare p {margin:.55em 0}
@container (max-width: 850px) {
  .storyboard .frames {grid-template-columns:51% 49%}
  .storyboard .script {padding:18px; gap:9px}
}
@container (max-width: 685px) {
  .storyboard .frames {display:block}
  .storyboard .cut svg {max-height:290px}
  .storyboard .track {padding:6px 6px 8px; gap:3px}
  .storyboard .track button {font-size:13px}
  .storyboard .track small {font-size:12px}
  .storyboard .script {padding:15px}
  .storyboard .clock {font-size:13px}
  .storyboard button {font-size:15px; gap:10px; padding-inline:10px}
}`;

function clock(s) {
  return [Math.floor(s/60), s%60].map(n => String(n).padStart(2,'0')).join(':');
}
const move = (action, label) => `<button type="button" data-move="${action}">${label}
  <svg viewBox="0 0 20 20" aria-hidden="true"><path d="M2 10h15m-6-6 6 6-6 6" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg></button>`;

function moves(step, choice) {
  if (step === 2) return move('A','<b>A</b> 偷看 3 號是哪家店') + move('B','<b>B</b> 聽他嫌 3 號哪裡不好');
  const next = ['看盲測規則', '看老闆打幾分', '', '看老闆摘下眼罩', '看最後一幕'];
  let controls = step < 5 ? move('next',next[step]) : '';
  if (step > 2) controls += choice === 'A' ? move('B','改走 B，先聽評語') : move('A','改走 A，先看名牌');
  if (step === 5) controls += move('reset','回到選擇題');
  return controls;
}

function timeline(clips, step, choice) {
  const labels = ['從頭看','規則','打分',choice ? choice + ' 路':'分支','合流','結尾'];
  return clips.map((clip,i) => `<button type="button" data-step="${i}"
    ${i===step?'aria-current="step"':''} ${i<step?'class="played"':''}
    ${!choice && i>2?'disabled':''}>${labels[i]}<small>${clock(clip.from)}</small></button>`).join('');
}

const comparison = `<div class="compare">
  <p><strong>兩條路，差在你什麼時候知道答案。</strong></p>
  <p><b>A 路</b>　00:14 翻名牌，到了 00:22，你等著看老闆的表情。</p>
  <p><b>B 路</b>　00:14 聽評語，到了 00:22，你才跟老闆一起知道答案。剪掉他說的「三號是我家的？」就會少了最關鍵的一句。</p>
</div>`;

export function mountStory(el, onChoice = () => {}) {
  el.innerHTML = `<style>${styles}</style><div class="storyboard" role="group" aria-label="可頌盲測互動分鏡">
    <div class="frames">
      <div class="cut"></div>
      <div class="script">
        <div class="clock"></div>
        <p class="quote" tabindex="-1"></p>
        <p class="note"></p>
        <div class="moves"></div>
      </div>
    </div>
    <div class="track" role="group" aria-label="跳到故事的指定時間"></div>
    <div class="summary"></div>
  </div>`;
  let step = 2, choice = null;
  const find = name => el.querySelector('.storyboard .' + name);
  function paint() {
    const clips = route(choice || 'A');
    const clip = clips[step];
    const atMerge = choice === 'A'
      ? '你已經看過名牌，現在終於等到他的反應。'
      : '直到他說出「三號是我家的」，你才跟他一起知道答案。';
    find('cut').innerHTML = scene(clip);
    find('clock').innerHTML = `<span>播放 ${clock(clip.from)}–${clock(clip.to)}</span><span>原片 ${clock(clip.start)}–${clock(clip.end)}</span>`;
    find('quote').textContent = clip.line;
    find('note').textContent = clip.note || atMerge;
    find('moves').innerHTML = moves(step, choice);
    find('track').innerHTML = timeline(clips, step, choice);
    find('summary').innerHTML = step === 5 ? comparison : '';
  }
  el.addEventListener('click', event => {
    const button = event.target.closest('button');
    if (!button || button.disabled) return;
    const action = button.dataset.move;
    if (action === 'A' || action === 'B') {
      choice = action;
      step = 3;
      onChoice(choice);
    } else if (action === 'next') {
      step++;
    } else if (action === 'reset') {
      step = 2;
      choice = null;
    } else if (button.hasAttribute('data-step')) {
      step = Number(button.dataset.step);
      if (step <= 2) choice = null;
    } else return;
    paint();
    find('quote').focus({preventScroll:true});
    const frame = find('cut');
    if (frame.getBoundingClientRect().bottom < 120) frame.scrollIntoView({block:'center'});
  });
  paint();
}
