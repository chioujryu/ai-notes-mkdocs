import {map, mm, mul, recorder, scale, sum} from '../../../javascripts/lesson-math.js';

const sides = ['左', '上', '右', '下'];
const vector = x => [x];
const col = x => x.map(v => [v]);

// The last 1×1 convolution is split into four groups of output channels.
// Fixed weights make the two distributions share a mean by construction.
function head(log, variant) {
  const x = [[1, variant === 'A' ? 0 : 1]];
  const w = [
    [[2, 10, 2, 2].map(Math.log), [4, 0.1, 1, 2.5].map(Math.log)],
    [[2, 2, 6, 6].map(Math.log), [0, 0, 0, 0]],
    [[4, 6, 4, 2].map(Math.log), [0, 0, 0, 0]],
    [[2, 4, 6, 4].map(Math.log), [0, 0, 0, 0]]
  ];
  return w.map((weights, i) => {
    const side = sides[i], out = mm(x, weights);
    log(side + '邊的距離分數', '1×64 · 64×16 → 1×16',
      i === 0 ? '第二個特徵代表左緣反光。A 取 0，B 取 1。四欄依序對應距離 0、1、2、3 格。這組權重用自然對數設計，偏置固定為零。'
              : '沿用同一個格點的特徵。這組權重的第二列全是 0，所以左緣反光不會改變' + side + '邊的分數。',
      ['X', x], '·', ['W' + side, weights], '=', ['z' + side, out]);
    return out[0];
  });
}

export function completeIoU(pred, truth, log = () => {}) {
  const boxes = [pred, truth];
  const size = boxes.map(([l,t,r,b]) => [r-l, b-t]);
  const centers = boxes.map(([l,t,r,b]) => [(l+r)/2, (t+b)/2]);
  const corner = (f, offset) => [0,1].map(i => f(pred[i+offset], truth[i+offset]));
  const inside = [corner(Math.max,0), corner(Math.min,2)];
  const outside = [corner(Math.min,0), corner(Math.max,2)];
  const dims = pair => pair[1].map((x,i) => Math.max(0, x-pair[0][i]));
  const [iw,ih] = dims(inside), [cw,ch] = dims(outside);
  const [ap,at] = size.map(([w,h]) => w*h);
  const intersection = iw*ih, union = ap+at-intersection;
  const iou = intersection/union;
  log('把對角座標換成寬高和中心', '2×4 → 2×2',
    '第一列是預測，第二列是標註。寬高取右下角減左上角，中心取兩角的平均，單位都是像素。',
    ['兩框',boxes], '→', ['寬、高',size], '↵', ['兩框',boxes], '→', ['中心 x、y',centers]);
  log('兩個框重疊多少', '2×4 → 2×2 → scalar',
    '交集的左上角取較大座標，右下角取較小座標。各軸相減後至少取 0，才不會在兩框分開時算出負寬度。',
    ['兩框',boxes], '→', ['交集兩角',inside], '→', ['寬、高',[[iw,ih]]],
    '↵', ['寬',iw], '×', ['高',ih], '=', ['交集面積',intersection]);
  log('算聯集，再求 IoU', '2×2 → 2×1 → scalar',
    '兩框面積相加會算兩次重疊區，所以扣掉一次交集。IoU 越接近 1，重疊比例就越高。',
    ['寬、高',size], '→', ['面積',[[ap],[at]]], '↵',
    ['預測',ap], '+', ['標註',at], '−', ['交集',intersection], '=', ['聯集',union],
    '↵', ['交集',intersection], '÷', ['聯集',union], '=', ['IoU',iou]);
  const delta = centers[0].map((x,i) => x-centers[1][i]);
  const rho2 = sum(delta.map(v => v*v)), c2 = cw*cw + ch*ch;
  log('中心偏移多遠', '2×2 → 1×2 → scalar',
    '先算預測中心減標註中心。兩個軸的差各自平方再相加，就有中心距離的平方。',
    ['中心',centers], '→', ['Δx、Δy',vector(delta)], '→', ['各軸平方',vector(delta.map(v => v*v))], '→', ['ρ²',rho2]);
  log('用外接框的對角線當比例尺', '2×4 → 2×2 → scalar',
    '包住兩框的最小軸對齊矩形，左上角取最小值、右下角取最大值。用對角線平方 c² 除掉影像尺寸的影響。',
    ['兩框',boxes], '→', ['外框兩角',outside], '→', ['寬、高',[[cw,ch]]], '↵',
    ['寬²',cw*cw], '+', ['高²',ch*ch], '=', ['c²',c2], '↵', ['ρ²',rho2], '÷', ['c²',c2], '=', ['中心項',rho2/c2]);
  const ratios = size.map(([w,h]) => w/h), angles = ratios.map(Math.atan);
  const angle = angles[1]-angles[0], v = 4/(Math.PI**2)*angle**2;
  const denominator = 1-iou+v;
  const alpha = denominator === 0 ? 0 : v/denominator;
  log('長條包裹被框成直的了嗎', '2×2 → 2×1 → scalar',
    '把寬高比轉成弧度，這樣很扁的盒子也有上限。兩個角度相差越多，形狀差異 v 就越大。',
    ['寬、高',size], '→', ['寬 ÷ 高',col(ratios)], '→', ['arctan',col(angles)], '↵',
    ['標註角',angles[1]], '−', ['預測角',angles[0]], '=', ['角度差',angle], '↵',
    ['4 ÷ π²',4/Math.PI**2], '×', ['角度差²',angle**2], '=', ['v',v]);
  const loss = 1-iou+rho2/c2+alpha*v;
  const alphaTerms = denominator === 0 ? [['完全重合，α 取',0]]
    : [['1 − IoU',1-iou], '+', ['v',v], '=', ['分母',denominator], '↵',
       ['v',v], '÷', ['分母',denominator], '=', ['α',alpha]];
  log('合成 Complete IoU loss', 'scalar',
    'α = v ÷ (1 − IoU + v)。若兩框完全重合，形狀項直接算 0。最後把重疊損失、中心項和形狀項加起來。',
    ['1',1], '−', ['IoU',iou], '=', ['1 − IoU',1-iou], '↵', ...alphaTerms, '↵',
    ['α',alpha], '×', ['v',v], '=', ['形狀項',alpha*v], '↵',
    ['1 − IoU',1-iou], '+', ['中心項',rho2/c2], '+', ['形狀項',alpha*v], '=', ['CIoU loss',loss]);
  return {iou, loss};
}

export function encodeTarget(t, count) {
  if (!Number.isFinite(t) || t < 0 || t > count-1) throw new RangeError('目標超出距離刻度範圍');
  const lo = Math.floor(t);
  return Array.from({length:count}, (_,k) => k === lo ? 1-(t-lo) : k === lo+1 ? t-lo : 0);
}

function distributionLoss(log, truth, anchor, stride, p) {
  const [x,y] = anchor, [l,t,r,b] = truth;
  const dist = [x-l, y-t, r-x, b-y], target = dist.map(n => n/stride);
  log('從標註框量出四個答案', '1×4 → 4×1',
    '用格點 x 減左界、格點 y 減上界，右界減 x、下界減 y。四個距離都除以步幅，換回格數才能對上模型。',
    ['格點',vector(anchor)], ['標註框',vector(truth)], '→', ['距離 px',col(dist)], '÷', ['步幅',stride], '=', ['目標 d',col(target)]);
  const lo = target.map(Math.floor), frac = target.map((d,i) => d-lo[i]);
  const q = target.map(d => encodeTarget(d, p[0].length));
  log('小數距離拆給相鄰兩個刻度', '4×1 → 4×16',
    '每列一條邊。先取整數部分 k，再把小數部分 f 分給 k+1，剩下的 1−f 給 k。整數距離全部放在 k。',
    ['d',col(target)], '→', ['k',col(lo)], '↵', ['d',col(target)], '−', ['k',col(lo)], '=', ['f',col(frac)],
    '↵', ['1−f、f',frac.map(f => [1-f,f])], '→', ['目標 Q',q]);
  const nll = map(p, n => -Math.log(n)), terms = mul(q, nll);
  const perSide = terms.map(sum), total = sum(perSide);
  log('每個刻度的扣分', '4×16 → 4×16',
    '把預測機率取負自然對數，再乘上標籤權重。左邊目標是 1.25 格，所以只有第 1 和第 2 格計入扣分。',
    ['P',p], '→', ['−ln P',nll], '↵', ['Q',q], '⊙', ['−ln P',nll], '=', ['各格損失',terms]);
  log('先加總各列，再平均四條邊', '4×16 → 4×1 → scalar',
    '每列的和是該邊的交叉熵。四邊等權，所以最後除以 4。拿左邊的數字對照下圖。',
    ['各格損失',terms], '→', ['四邊損失',col(perSide)], '→', ['合計',total],
    '↵', ['合計',total], '÷', ['邊數',4], '=', ['DFL',total/4]);
  return {dfl:total/4, q, perSide};
}

export function forward(variant = 'A') {
  const book = {}, z = head(recorder(book, 'head'), variant);
  const normalize = recorder(book, 'distribution');
  normalize('把四條邊的分數排成四列', '4 組 1×16 → 4×16',
    '四列從上到下固定是左、上、右、下。每條邊各猜自己的距離，機率要分四次算。',
    ...z.flatMap((r,i) => [[sides[i],vector(r)],'↵']), '→', ['Z',z]);
  const peak = z.map(r => Math.max(...r)), shifted = map(z,(v,i) => v-peak[i]);
  const exp = map(shifted,Math.exp), den = exp.map(sum);
  const p = map(exp, (v,i) => v/den[i]);
  normalize('先減掉每一列的最大值', '4×16 − 4×1 → 4×16',
    '每條邊各有一個最大分數。同列一起平移，機率比例不變，卻能避免指數變得太大。',
    ['Z',z], '−', ['列最大值',col(peak)], '=', ['差值 D',shifted]);
  normalize('每條邊各做一次 Softmax', '4×16 → 4×1 → 4×16',
    '取指數後按列加總。每個數除以自己那一列的和，就得到那條邊落在各刻度的機率。',
    ['D',shifted], '→', ['exp(D)',exp], '→', ['列和',col(den)], '↵',
    ['exp(D)',exp], '÷', ['列和',col(den)], '=', ['P',p]);
  const decode = recorder(book, 'decode'), bins = col([0,1,2,3]);
  const expected = mm(p, bins);
  decode('用整列機率求期望距離', '4×16 · 16×1 → 4×1',
    '每個刻度乘上它的機率，再加總。用期望值就能表達 1.25 格，取機率最大的刻度會丟掉小數。',
    ['P',p], '·', ['刻度',bins], '=', ['距離（格）',expected]);
  const wideP = p.map(row => [...row,...Array(12).fill(0)]);
  const ticks = Array.from({length:16}, (_,k)=>[k]);
  book.decode.at(-1).preview = {
    note:'這裡只示範解碼。保留前四格機率，刻度 4 到 15 的機率設為 0，讓每列的總和仍為 1。',
    items:[['機率',wideP], '·', ['刻度',ticks], '=', ['期望距離',mm(wideP,ticks)]],
  };
  const stride = 16, index = [[20,15]], center = map(index,i => i+0.5);
  const anchor = scale(center,stride)[0];
  const pixels = scale(expected,stride);
  const [x,y] = anchor, [[l],[t],[r],[b]] = pixels;
  const truth = [308,232,364,272], pred = [x-l,y-t,x+r,y+b];
  decode('回到相機畫面的像素座標', '1×2 → 1×2，4×1 → 4×1',
    '從 0 開始數格子，往內走半格才是格心。這一層一步跨 16 像素，格心與邊距都要乘上 16。',
    ['格子 x、y',index], '+', ['半格',0.5], '=', ['格心',center], '↵',
    ['格心',center], '×', ['步幅',stride], '=', ['格點 px',vector(anchor)], '↵',
    ['距離（格）',expected], '×', ['步幅',stride], '=', ['距離 px',pixels]);
  decode('四條邊還原成預測框', '4×1 → 1×4',
    '影像原點在左上方。往左、往上用減的，往右、往下用加的。最後排成左、上、右、下四個座標。',
    ['格點展開',[[x,y,x,y]]], '+', ['帶方向的距離',[[-l,-t,r,b]]], '=', ['預測框',vector(pred)]);
  const {iou,loss} = completeIoU(pred,truth,recorder(book,'ciou'));
  const {dfl,q,perSide} = distributionLoss(recorder(book,'dfl'),truth,anchor,stride,p);
  const total = loss + 0.25*dfl;
  recorder(book,'result')('把兩種定位誤差合起來', 'scalar',
    '這個例子只有一個已配對的正樣本。CIoU loss 權重設 1，DFL 權重設 0.25，只算定位分支。',
    ['DFL',dfl], '×', ['權重',0.25], '=', ['加權後',0.25*dfl], '↵',
    ['CIoU loss',loss], '+', ['加權後',0.25*dfl], '=', ['定位損失',total]);
  return {book, pred, truth, p, q, anchor, perSide, metrics:{
    '左距（格）':expected[0][0], 'IoU':iou, 'CIoU loss':loss, 'DFL':dfl, '定位損失':total
  }};
}

function packageView({pred, truth, anchor}) {
  const box = ([x,y,r,b]) => `x="${x}" y="${y}" width="${r-x}" height="${b-y}"`;
  return `<figure>
    <svg viewBox="0 0 540 256" role="img" aria-label="俯視輸送帶，橘色虛線預測框比綠色包裹標註框窄而高，黑點是特徵格心。">
      <rect x="0" y="32" width="540" height="192" fill="#e6eff7"/>
      <path d="M0 32H540M0 224H540" stroke="#9bb4c6" stroke-width="6"/>
      <path d="M16 48H524M16 208H524" stroke="#9bb4c6" stroke-width="2" stroke-dasharray="12 10"/>
      <g transform="scale(2.8) translate(-240 -200)">
        <rect ${box(truth)} fill="#f6d6a8" stroke="#0d7069" stroke-width="1.4"/>
        <path d="M336 233V271" stroke="#d09c63" stroke-width="6"/>
        <path d="M336 233V271" stroke="#785739" stroke-width=".5"/>
        <rect x="342" y="249" width="17" height="16" fill="white"/>
        <path d="M344 251H357M344 253H351M344 255H354" stroke="#607588" stroke-width=".8"/>
        <path d="M344 259H357" stroke="#17314a" stroke-dasharray="1 1 .4 .6 .5 .2" stroke-width="5"/>
        <rect ${box(pred)} fill="none" stroke="#b74b16" stroke-width="1.4" stroke-dasharray="3 1.6"/>
        <circle cx="${anchor[0]}" cy="${anchor[1]}" r="2.2" fill="#17314a" stroke="white" stroke-width=".6"/>
      </g>
      <g font-size="16" font-weight="600" fill="#17314a">
        <text x="16" y="22" fill="#b74b16">預測框</text>
        <path d="M77 17H160L190.4 45" fill="none" stroke="#b74b16" stroke-width="2"/>
        <text x="425" y="101" fill="#0d7069">標註框</text>
        <path d="M414 96H348" stroke="#0d7069" stroke-width="2"/>
        <text x="14" y="138">格心 (328, 248)</text>
        <path d="M140 134H240" stroke="#17314a" stroke-width="1.5"/>
        <path d="M398 164H508L499 156M508 164L499 172" stroke="#14588c" fill="none" stroke-width="2"/>
        <text x="396" y="191" fill="#14588c">移動方向</text>
      </g>
    </svg>
    <figcaption>相機畫面局部放大。兩個框的左邊界剛好疊在一起，預測框卻漏了右側的條碼。</figcaption>
  </figure>`;
}

export function visual(key, run, fmt) {
  if (key === 'opening') return packageView(run);
  const {p,q,perSide} = run;
  const groups = p[0].map((value, i) => {
    const x = 85+i*125;
    return `<g transform="translate(${x} 0)">
      <rect x="-37" y="${206-value*176}" width="34" height="${value*176}" fill="#14588c"/>
      <rect x="3" y="${206-q[0][i]*176}" width="34" height="${q[0][i]*176}" fill="#0d7069"/>
      <text x="-20" y="${196-value*176}" fill="#14588c">${Math.round(value*16)}/16</text>
      <text x="20" y="${196-q[0][i]*176}" fill="#0d7069">${Math.round(q[0][i]*16)}/16</text>
      <text y="231">${i} 格</text></g>`;
  }).join('');
  return `<figure>
    <svg viewBox="0 0 540 242" role="img" aria-label="左邊界四個刻度的預測機率與標註權重。每對左藍右綠，數值為十六分之幾。">
      <g font-size="16" font-weight="600">
        <text x="40" y="25" fill="#14588c">■ 預測 P</text>
        <text x="164" y="25" fill="#0d7069">■ 目標 Q</text>
        <text x="500" y="25" text-anchor="end" fill="#17314a">左邊界</text>
      </g>
      <path d="M26 206H514M26 118H514" stroke="#b7cbd9" fill="none"/>
      <g font-size="15" text-anchor="middle" fill="#17314a">${groups}</g>
    </svg>
    <figcaption>左邊的交叉熵是 ${fmt(perSide[0])}。綠色的 12/16 和 4/16 是固定的目標。切換反光情境，留意藍色的 1 格少了多少機率。</figcaption>
  </figure>`;
}
