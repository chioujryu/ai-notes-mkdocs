import {map, project, recorder, sum} from '../../../javascripts/lesson-math.js';

// Keep log probabilities in log space, even when exp(shift) underflows.
export function classify(z,labels,book={}) {
  const shift=recorder(book,'shift'), soft=recorder(book,'softmax');
  const logs=recorder(book,'logp'), pick=recorder(book,'target'), end=recorder(book,'result');
  const peak=shift('找出這張照片的最高分','32×3 → 32×1','沿類別軸取最大值。每張照片只和自己的三個分數比。',
    ['Z',z],'→','max',['m',z.map(row=>[Math.max(...row)])]);
  const d=shift('讓最大值落在 0','32×3 − 32×1 → 32×3','dᵢ = zᵢ − m。同列共用一個 m，差距不會改變。',
    ['Z',z],'−',['m',peak],'=',['d',map(z,(v,i)=>v-peak[i][0])]);
  const e=soft('先把分數差轉成正數','32×3 → 32×3','對每個位置算 exp(dᵢ)。最高分的權重是 exp(0) = 1。',
    'exp',['d',d],'=',['eᵈ',map(d,Math.exp)]);
  const den=soft('把三個權重加起來','32×3 → 32×1','s = Σⱼ exp(dⱼ)。三個類別要分同一份機率，先算出總量。',
    'Σ',['eᵈ',e],'=',['s',e.map(row=>[sum(row)])]);
  const p=soft('每個類別分到多少？','32×3 ÷ 32×1 → 32×3','pᵢ = exp(dᵢ) / s。分子越大，分到的機率就越多。',
    ['eᵈ',e],'÷',['s',den],'=',['p',map(e,(v,i)=>v/den[i][0])]);
  const logDen=logs('把分母轉成對數','32×1 → 32×1','ln 是自然對數。先把每列共用的分母算一次。',
    'ln',['s',den],'=',['ln s',map(den,Math.log)]);
  const lp=logs('直接算 LogSoftmax','32×3 − 32×1 → 32×3','ln pᵢ = ln(exp(dᵢ) / s) = dᵢ − ln s。省去對極小的機率取對數。',
    ['d',d],'−',['ln s',logDen],'=',['ln p',map(d,(v,i)=>v-logDen[i][0])]);
  const y=pick('把人工答案放到對應的欄位','32 → 32×3','類別從 0 編號。one-hot 只把答案那格設為 1。',
    ['類別',labels.map(c=>[c])],'→',['Y',map(z,(_,i,j)=>Number(j===labels[i]))]);
  const matched=pick('只保留正確類別的對數機率','32×3 ⊙ 32×3 → 32×3','元素乘法 ⊙ 讓其他兩格歸零，即使它們分數比較高也一樣。',
    ['Y',y],'⊙',['ln p',lp],'=',['Y ⊙ ln p',map(lp,(v,i,j)=>v*y[i][j])]);
  const chosen=pick('沿類別加總','32×3 → 32×1','Σⱼ yⱼ ln pⱼ = ln p正解。等價於依標籤取出正確欄位。',
    'Σ',['Y ⊙ ln p',matched],'=',['ln p正解',matched.map(row=>[sum(row)])]);
  const nll=end('變成負對數概似（NLL）','32×1 → 32×1','ℓ = −ln p正解。正解的機率越接近 1，這筆代價就越接近 0。',
    '−',['ln p正解',chosen],'=',['ℓ',map(chosen,v=>-v)]);
  const total=end('加總這批照片的損失','32×1 → scalar','這裡每張都有效，沒有略過標籤，也沒有另外加權。',
    'Σ',['ℓ',nll],'=',['總和',sum(nll.flat())]);
  const loss=end('用有效照片數取平均','scalar ÷ scalar → scalar','L = Σᵢ ℓᵢ / N。手算只放一張，所以 N = 1。',
    ['總和',total],'÷',['N',z.length],'=',['CE',total/z.length]);
  return {p,loss};
}

export function forward(variant='A') {
  const book={}, x=variant==='A'?[[.6,1,-.4,.2]]:[[-.6,1.4,1,.2]];
  const w=[[.5,-.3,.1],[.2,.4,-.5],[-.6,.2,.3],[.1,-.2,.7]];
  const z=project(recorder(book,'head'),'把特徵投影到三種判斷','32×2048 · 2048×3 → 32×3',
    x,w,[[.44,.2,-.38]]);
  const {p,loss}=classify(z,[1],book);
  return {book,variant,p,loss,metrics:{'正常機率':p[0][0],'刮傷機率':p[0][1],'交叉熵':loss}};
}

function curve(p,loss) {
  const X=v=>47+515*v, Y=v=>206-v*40;
  const pts=Array.from({length:100},(_,i)=>(i?'L':'M')+X((i+1)/100)+' '+Y(-Math.log((i+1)/100))).join(' ');
  return `<figure><svg role="img" aria-label="刮傷機率越高，負對數損失越小，圓點是本例" viewBox="0 0 608 254">
    <g fill="#405772" font-size="15" text-anchor="end">
    ${[0,1,2,3,4].map(l=>`<path d="M47 ${Y(l)}H562" stroke="#d6e2ea"/><text x="34" y="${Y(l)+5}">${l}</text>`).join('')}
    ${[0,.25,.5,.75,1].map(v=>`<text x="${X(v)}" y="226" text-anchor="middle">${v}</text>`).join('')}
    <text x="60" y="21">Loss</text><text x="564" y="247">p（刮傷）</text></g>
    <path d="${pts}" stroke="#0d7069" stroke-width="3" fill="none"/>
    <path d="M47 ${Y(loss)}H${X(p)}V206" stroke="#b74b16" stroke-dasharray="4 3" fill="none"/>
    <circle cx="${X(p)}" cy="${Y(loss)}" r="6" stroke="white" stroke-width="2" fill="#b74b16"/>
    <text x="${X(p)+9}" y="${Y(loss)-14}" font-size="17" fill="#9a410f">L ≈ ${loss.toFixed(3)}</text></svg>
    <figcaption>橫軸只看正解「刮傷」那一格。機率從 0.1 升到 0.9，代價會從 2.3026 降到 0.1054。切換光線看看圓點會跑到哪裡。</figcaption></figure>`;
}

export function visual(key,{variant,p,loss},fmt) {
  const side=variant==='B', probs=p[0];
  if(key==='curve') return curve(probs[1],loss);
  if(key==='decision') return `<p class="insight">這次排第一的是「${side?'刮傷':'正常'}」。人工標籤仍然是「刮傷」，所以取第二格的 ${fmt(probs[1])}。</p>`;
  return `<figure><svg viewBox="0 0 610 232" role="img" aria-label="手機背蓋上的刮傷與模型對三類的預測機率">
    <defs><pattern id="belt" width="10" height="10" patternUnits="userSpaceOnUse"><path d="M5 0V10" stroke="#d6e2e9" stroke-width="2"/></pattern></defs>
    <path d="M0 18H225M0 205H225" stroke="#8ba0b4" stroke-width="2"/>
    <path d="M0 23H225V200H0Z" fill="url(#belt)"/>
    <g transform="translate(70,31) rotate(-10,40,76)">
    <rect x="-4" y="0" width="91" height="164" rx="14" fill="#b5c8d9" stroke="#314c67" stroke-width="2"/>
    <rect width="33" height="50" x="4" y="8" rx="10" fill="#dce7ee" stroke="#314c67"/>
    <circle cx="16" cy="21" r="8" fill="#19354f"/><circle cx="16" cy="43" r="8" fill="#19354f"/><circle cx="29" cy="32" r="4" fill="white"/>
    <path d="M9 125L35 19H75L44 125Z" fill="#f8fcff" opacity="${side ? .13 : .56}"/>
    <path d="M27 109L43 92 42 91 63 73" fill="none" stroke="${side?'#304358':'#8399a5'}" stroke-width="2"/>
    </g>
    <circle cx="118" cy="124" r="31" stroke="#ad4813" stroke-width="2" fill="none"/>
    <path d="M144 141L176 165H222" stroke="#ad4813" fill="none"/>
    <text x="177" y="188" fill="#843908" font-size="19">刮傷</text>
    <g fill="#223c55" font-size="17"><text x="256" y="33" font-weight="bold">模型看到的三種可能</text>
    ${['正常','刮傷','髒污'].map((label,i)=>`<g transform="translate(256,${i*49+71})">
      <text y="6">${label}</text><rect x="50" y="-9" width="210" height="18" fill="#e2ebf1"/>
      <rect x="50" y="-9" width="${210*probs[i]}" height="18" fill="${i===1?'#0d7069':'#496b91'}"/>
      <text x="340" text-anchor="end" y="6">${(100*probs[i]).toFixed(1)}%</text></g>`).join('')}</g>
    </svg><figcaption>${side?'側光下，細小的凹痕投下陰影，模型把刮傷排到第一。':'正面反光蓋住細痕。模型最相信「正常」，這支手機卻會被品管攔下來。'}</figcaption></figure>`;
}
