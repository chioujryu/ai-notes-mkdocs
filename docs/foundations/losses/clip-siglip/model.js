import {grid, map, mm, mul, recorder, scale, sigmoid, sum, tr} from '../../../javascripts/lesson-math.js';

const column = xs => xs.map(value => [value]);

function project(log, variant) {
  const photos = [[4,-1,0,1], [2,3,0,1], [0,0,2,0]];
  const copy = [[2,2,0], variant === 'A' ? [-1,1,0] : [3.5,8.5,0], [-1.5,1.5,4]];
  const wi = [[1,0,0], [0,1,0], [0,0,1], [1,1,0]];
  const wt = [[1,-1,0], [1,1,0], [0,0,1]];
  const images = mm(photos,wi), texts = mm(copy,wt);
  log('影像投影', '3×768 · 768×512 → 3×512',
    '三列依序代表紅鞋、藍鞋和提袋的影像特徵。同一個投影矩陣會把每張圖轉成相同長度的向量。',
    ['影像特徵',photos], '·', ['Wᵢ',wi], '=', ['I',images]);
  log('文字投影', '3×512 · 512×512 → 3×512',
    '文字有自己的權重。只改第二筆文案，所以切換情境時，兩個投影結果中只有 T 的第二列會改變。',
    ['文字特徵',copy], '·', ['Wₜ',wt], '=', ['T',texts]);
  return {images, texts};
}

function unit(log, x, title, label) {
  const squares = mul(x,x), total = squares.map(sum), length = total.map(Math.sqrt);
  const normalized = map(x, (v,i) => v/length[i]);
  log(title + '向量有多長', '3×512 → 3×1',
    '每個元素平方，沿著同一列加起來，最後開根號。三列各得到自己的 L2 長度。',
    [label,x], '⊙', [label,x], '=', ['各項平方',squares], '↵',
    ['各項平方',squares], '→', ['列和',column(total)], '→', ['開根號',column(length)]);
  log(title + '只留方向', '3×512 ÷ 3×1 → 3×512',
    '同一列的每個數都除以這列的長度。現在三列的長度都是 1，向量較長的商品不會只靠長度拿高分。',
    [label,x], '÷', ['長度',column(length)], '=', ['單位向量 '+label,normalized]);
  return normalized;
}

function similarity(book, images, texts) {
  const log = recorder(book,'score');
  const transposed = tr(texts);
  log('把每句文案轉成一欄', '3×512 → 512×3',
    '把文字向量轉置，第一欄放紅鞋文案，第二欄放藍鞋文案，第三欄放提袋文案。手算剛好是方陣，仍然要交換列和欄。',
    ['文字單位向量',texts], '→', ['文字轉置',transposed]);
  const cosines = mm(images,transposed);
  log('所有圖片對所有文案', '3×512 · 512×3 → 3×3',
    '單位向量的內積就是餘弦相似度。第一列第二欄表示紅鞋照片與第二句文案有多像，第二列第一欄則換成藍鞋照片與第一句文案。',
    ['圖片單位向量',images], '·', ['文字轉置',transposed], '=', ['S',cosines]);
  book.score.at(-1).unitWidth = 512;
  const tau = 0.25, z = scale(cosines, 1/tau);
  log('用溫度拉開差距', '3×3 → 3×3',
    '這次設 τ = 0.25。相似度除以 τ，等於把每個分數乘 4。排名保持一樣，下一步的機率差距會改變。',
    ['1',1], '÷', ['溫度 τ',tau], '=', ['倍率',1/tau], '↵',
    ['S',cosines], '×', ['倍率',1/tau], '=', ['Z',z]);
  return z;
}

// A row is one query. Computing -log p from shifted scores avoids log(0)
// when a wrong candidate has a far larger score than the correct one.
export function infoNCE(z, log = () => {}) {
  const n = z.length, target = grid(n,n,(i,j) => Number(i===j));
  const peak = z.map(r => Math.max(...r)), shifted = map(z,(x,i) => x-peak[i]);
  const exp = map(shifted,Math.exp), den = exp.map(sum);
  const p = map(exp, (x,i) => x/den[i]);
  log('每個查詢先減掉最高分', '3×3 − 3×1 → 3×3',
    '同一列減掉相同的數，Softmax 的分子和分母會約掉同一個倍數。最大值變成 0，取指數就不會太大。',
    ['分數',z], '−', ['列最大值',column(peak)], '=', ['差值 D',shifted]);
  log('把分數換成候選機率', '3×3 → 3×1 → 3×3',
    '先取指數，每列加總，再讓每個候選除以自己那一列的總和。三個候選合起來正好是 1。',
    ['D',shifted], '→', ['exp(D)',exp], '→', ['列和 R',column(den)],
    '↵', ['exp(D)',exp], '÷', ['R',column(den)], '=', ['機率 P',p]);
  const masked = mul(p,target), correct = masked.map(sum);
  log('取出三個正解', '3×3 → 3×1',
    '同一件商品在圖片和文字的排序相同。單位矩陣只讓對角線通過，把每列剩下的機率加起來就是正解機率。',
    ['P',p], '⊙', ['配對標籤',target], '=', ['只留正解',masked], '→', ['P⁺',column(correct)]);
  const lnDen = den.map(Math.log), pos = shifted.map((r,i) => r[i]);
  const penalties = lnDen.map((d,i) => d-pos[i]), total = sum(penalties);
  log('正解機率越低，這次搜尋扣得越多', '3×1 → scalar',
    '−ln P⁺ = −ln(exp(D⁺) ÷ R) = ln R − D⁺。用右邊的式子算，就算正解的機率非常小，也不用直接對 0 取對數。',
    ['R',column(den)], '→', ['ln R',column(lnDen)], '↵',
    ['ln R',column(lnDen)], '−', ['正解差值 D⁺',column(pos)], '=', ['−ln P⁺',column(penalties)], '↵',
    ['逐筆損失',column(penalties)], '→', ['合計',total], '÷', ['查詢數',n], '=', ['InfoNCE',total/n]);
  return {p, mean:total/n};
}

export function sigmoidPairs(z, bias, log = () => {}) {
  const n = z.length, y = grid(n,n, (i,j) => i===j ? 1 : -1);
  const adjusted = map(z,x => x+bias), probs = map(adjusted,sigmoid);
  log('給每個配對一個判斷門檻', '3×3 → 3×3',
    '沿用剛才的倍率，再加一個教學用偏置 −2。把每格分數各自送進 sigmoid，得到這一對吻合的分數，各列不需要加起來等於 1。',
    ['Z',z], '+', ['偏置 b',bias], '=', ['U',adjusted], '↵', ['U',adjusted], '→', ['σ(U)',probs]);
  const signed = mul(y,adjusted);
  log('配對正確時，帶符號分數要大', '3×3 → 3×3',
    '同商品標 +1，不同商品標 −1。希望正對的 U 大、負對的 U 小。把標籤乘進去，兩種情況都希望 M 大。',
    ['標籤 Y',y], '⊙', ['U',adjusted], '=', ['M',signed]);
  const minus = scale(signed,-1), positive = map(minus,x => Math.max(x,0));
  const decay = map(minus,x => Math.exp(-Math.abs(x))), tail = map(decay,Math.log1p);
  const pairs = map(positive,(v,i,j) => v + tail[i][j]);
  log('逐對計算 −ln σ(M)', '3×3 → 3×3',
    '令 x = −M。直接算 ln(1 + exp(x)) 可能溢位，所以把正的部分提出來，改用 max(x, 0) + ln(1 + exp(−|x|))。',
    ['M',signed], '×', ['負號',-1], '=', ['x',minus], '↵',
    ['x',minus], '→', ['max(x, 0)',positive], '↵',
    ['x',minus], '→', ['exp(−|x|)',decay], '→', ['ln(1 + exp(−|x|))',tail],
    '↵', ['正的部分',positive], '+', ['對數項',tail], '=', ['逐對損失',pairs]);
  return pairs;
}

export function forward(variant = 'A') {
  const book = {};
  const {images,texts} = project(recorder(book,'head'),variant);
  const norm = recorder(book,'norm');
  const unitI = unit(norm,images,'圖片','I'), unitT = unit(norm,texts,'文字','T');
  const z = similarity(book,unitI,unitT);
  const i2t = infoNCE(z,recorder(book,'image'));
  const text = recorder(book,'text');
  text('把第二欄轉成第二列', '3×3 → 3×3',
    '查詢改成文案，候選改成圖片。把原始分數轉置後重新做 Softmax。轉置剛才的機率會用到錯的分母。',
    ['Z',z], '→', ['Zᵀ',tr(z)]);
  const t2i = infoNCE(tr(z),text);
  const pairs = sigmoidPairs(z,-2,recorder(book,'siglip'));
  const result = recorder(book,'result');
  const clip = (i2t.mean + t2i.mean)/2;
  result('CLIP 平均兩種查詢方向', '2 個 scalar → scalar',
    '兩個方向各自先平均三次搜尋，再各取一半。藍鞋圖找文案和藍鞋文案找圖是兩個不同的問題。',
    ['圖找文',i2t.mean], '+', ['文找圖',t2i.mean], '=', ['雙向和',i2t.mean+t2i.mean], '↵',
    ['雙向和',i2t.mean+t2i.mean], '÷', ['方向數',2], '=', ['CLIP',clip]);
  const byImage = pairs.map(sum), total = sum(byImage), siglip = total/z.length;
  result('SigLIP 加完所有配對，再除以圖片數', '3×3 → 3×1 → scalar',
    '原論文把每張圖對所有文字的損失加起來，再對圖片平均。三張照片構成九個配對，分母用 3。',
    ['逐對損失',pairs], '→', ['逐圖加總',column(byImage)], '→', ['總和',total],
    '↵', ['總和',total], '÷', ['圖片數',z.length], '=', ['SigLIP',siglip]);
  return {variant, book, z, i2t, t2i, pairs, metrics:{
    '第二句選中藍鞋':t2i.p[1][1], '圖找文':i2t.mean, '文找圖':t2i.mean, CLIP:clip, SigLIP:siglip
  }};
}

function shoe(x, color, overlay) {
  return `<g transform="translate(${x} 23)" stroke-linejoin="round">
    <ellipse cx="76" cy="68" rx="65" ry="5" fill="#c4d4df"/>
    <path d="M13 50Q10 33 21 13Q27 26 46 24L59 9Q81 32 112 39L132 44Q142 47 140 55L80 62Z" fill="${color}" stroke="#17314a" stroke-width="1.5"/>
    <path d="M14 46L21 20Q24 29 37 29L47 49ZM84 51L100 36L114 40L106 52ZM119 42L132 45Q139 47 140 54L111 54Z" fill="${overlay}"/>
    <path d="M48 42L64 29L67 35L57 44ZM62 45L76 35L80 40L72 46Z" fill="#fff4dd"/>
    <path d="M65 16L55 22M73 22L63 28M81 28L71 33M89 33L80 38" stroke="white" stroke-width="3.4" stroke-linecap="round"/>
    <path d="M11 47Q22 43 63 49Q109 57 141 51L142 57Q133 68 79 65L13 62Z" fill="white" stroke="#17314a" stroke-width="1.7"/>
    <path d="M19 57L51 58M63 60L95 61M105 61L129 58" stroke="#95aebe" stroke-width="2.5"/>
    <path d="M18 64L43 65M60 66L85 67M100 67L120 65" stroke="#17314a" stroke-width="2.5"/>
  </g>`;
}

function catalog(second) {
  const names = ['紅色跑鞋',second,'帆布提袋'];
  return `<figure>
    <svg viewBox="0 0 540 166" role="img" aria-label="三件商品由左到右，紅色跑鞋，藍鞋的文案是${second}，最後是帆布提袋。">
      ${names.map((name,i) => `<g transform="translate(${i*180+5} 0)">
        <rect x="0" y="4" width="170" height="104" fill="#e6eff7"/>
        <path d="M85 108V130" stroke="${i===1?'#b74b16':'#718da2'}" stroke-width="1.8"/>
        <circle cx="85" cy="130" r="3" fill="${i===1?'#b74b16':'#718da2'}"/>
        <text x="85" y="154" text-anchor="middle" font-weight="600" fill="${i===1?'#b74b16':'#17314a'}" font-size="19">${name}</text>
      </g>`).join('')}
      ${shoe(13,'#c84032','#9c2b25')}${shoe(193,'#2575b7','#16476d')}
      <g transform="translate(404 16)">
        <ellipse cx="46" cy="76" rx="47" ry="5" fill="#c4d4df"/>
        <path d="M26 29C24 -6 68 -6 66 29" stroke="#0d7069" stroke-width="6" fill="none"/>
        <path d="M6 24H86L80 76H12Z" fill="#ffedcb" stroke="#17314a" stroke-width="1.5"/>
        <path d="M26 24L29 76M66 24L63 76" stroke="#0d7069" stroke-width="5"/>
        <path d="M11 67H81L80 76H12Z" fill="#0d7069"/>
        <circle cx="46" cy="46" r="9" fill="#d8984c"/>
      </g>
    </svg>
    <figcaption>上排是圖片，下排是配套的文案。今天要測的是中間那句「${second}」。三件商品的配對標籤始終固定。</figcaption>
  </figure>`;
}

export function visual(key, run, fmt) {
  const second = run.variant === 'A' ? '藍色跑鞋' : '輕量跑鞋';
  if (key === 'opening') return catalog(second);
  const p = run.t2i.p;
  const cells = p.map((row, i) => row.map((v,j) => {
    const x = 114+j*140, y = 46+i*57;
    return `<g>
      <rect x="${x}" y="${y}" width="133" height="50" fill="#14588c" fill-opacity="${0.05 + 0.95*v}"/>
      ${i===j ? `<rect x="${x-1}" y="${y-1}" width="135" height="52" fill="none" stroke="#b74b16" stroke-width="2.5"/>` : ''}
      <text x="${x+66}" y="${y+31}" font-weight="600" font-size="17" fill="${v>=0.63?'white':'#17314a'}">${fmt(v)}</text>
    </g>`;
  }).join('')).join('');
  return `<figure>
    <svg viewBox="0 0 540 218" role="img" aria-label="文字找圖片的機率熱圖。第二句文案選中藍鞋的機率為 ${fmt(p[1][1])}。">
      <g font-size="17" text-anchor="middle" fill="#17314a">
        ${['紅鞋圖','藍鞋圖','提袋圖'].map((s,i) => `<text x="${180+i*140}" y="26">${s}</text>`).join('')}
        ${['紅色跑鞋',second,'帆布提袋'].map((s,i) => `<text x="55" y="${77+i*57}" fill="${i===1?'#b74b16':'#17314a'}">${s}</text>`).join('')}
        ${cells}
      </g>
    </svg>
    <figcaption>橘框圈出商品資料裡的正解，藍色越深表示機率越高。第二句文案最容易搜到${p[1][0]>p[1][1]?'紅':'藍'}鞋，配到藍鞋的機率是 ${fmt(p[1][1])}。</figcaption>
  </figure>`;
}
