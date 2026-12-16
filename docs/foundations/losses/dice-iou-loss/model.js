import {grid, map, scale, mul, sum, recorder, project} from '../../../javascripts/lesson-math.js';

const eps = 1e-5;
const image = '1×1×512×512';
const plane = (name, x) => [name, x, '1×1×3×4'];

export function overlap(p, y) {
  const product = mul(p, y);
  const area = sum(p.flat()), target = sum(y.flat()), intersection = sum(product.flat());
  const total = area + target, union = total - intersection;
  const dice = (2 * intersection + eps) / (total + eps);
  const iou = (intersection + eps) / (union + eps);
  return {product, area, target, intersection, total, union, dice, iou};
}

export function forward(variant = 'A') {
  const book = {};
  const y = grid(3, 4, (_,j) => Number(j === 1));
  const x = grid(3, 4, (_,j) => j === (variant === 'B' ? 2 : 1) ? 2 : 0);
  const rows = x.flat().map(v => [v]);
  const head = recorder(book, 'head');
  head('每個像素排成一列', '1×32×512×512 → 262144×32',
    '先讓通道排到最後，再從左到右、從上到下讀。小圖只有一個特徵，所以每列只放一個值。',
    plane('特徵圖', x), '→', ['X', rows]);
  const flat = project(head, '每一格共用一組權重', '262144×32 · 32×1 → 262144×1', rows, [[3]], [[-3]]);
  const z = grid(3, 4, (i,j) => flat[4*i+j][0]);
  head('把分數排回原位', '262144×1 → '+image, '橫著四格就換行。保留原來的位置，才能和人工標註一一對上。',
    ['分數', flat], '→', plane('z', z));

  const neg = scale(z, -1), e = map(neg, Math.exp), den = map(e, v => v + 1), p = map(den, v => 1/v);
  const soft = recorder(book, 'soft');
  soft('先算分母', image, '每個位置只看自己的分數，別對整張圖做 softmax。刮痕可以同時佔好幾格。',
    ['係數', -1], '×', plane('z', z), '=', plane('−z', neg), '↵', 'exp', plane('−z', neg), '=', plane('指數項', e),
    '↵', ['常數', 1], '+', plane('指數項', e), '=', plane('分母', den));
  soft('保留小數', image, '一格如果只有六成把握，就先算 0.6 格。稍後用這些數字加總面積。',
    ['常數', 1], '÷', plane('分母', den), '=', plane('P', p));

  const scores = overlap(p, y);
  const {product, area, target, intersection: i, total, union, dice, iou} = scores;
  const sizes = recorder(book, 'sizes');
  sizes('找出重疊的位置', image+' → scalar', '標成刮痕的地方乘 1，其他乘 0。只剩下模型在正確位置給的份量。',
    plane('P', p), '⊙', plane('Y', y), '=', plane('重疊', product), '↵',
    'Σ', plane('重疊', product), '=', ['交集 I', i]);
  sizes('兩張圖各算一次面積', image+' → scalar', '只加總高跟寬。一次算一張圖、一個前景類別，單位是格。',
    'Σ', plane('P', p), '=', ['預測面積', area], '↵',
    'Σ', plane('Y', y), '=', ['真實面積', target], '↵',
    ['預測面積', area], '+', ['真實面積', target], '=', ['面積和 S', total]);

  const logDice = recorder(book, 'dice');
  logDice('重疊部分算兩份', 'scalar', '分母把兩張圖的面積直接相加，所以重疊也算了兩次。分子乘 2 才能對齊。',
    ['倍數', 2], '×', ['交集 I', i], '=', ['2I', 2*i]);
  const logIou = recorder(book, 'iou');
  logIou('聯集只留一份重疊', 'scalar', '從面積和扣掉一次交集，得到兩張圖合在一起佔了幾格。',
    ['面積和 S', total], '−', ['交集 I', i], '=', ['聯集 U', union]);
  for (const [log, label, top, bottom, score] of [
    [logDice, 'Dice', ['2I', 2*i], ['S', total], dice],
    [logIou, 'IoU', ['I', i], ['U', union], iou]
  ]) {
    const n = top[1]+eps, d = bottom[1]+eps;
    log(label+' 重疊分數', 'scalar', '分子與分母各加同一個 ε。ε = 10⁻⁵，避免空白圖除以 0。',
      top, '+', ['ε', eps], '=', ['分子', n], '↵',
      bottom, '+', ['ε', eps], '=', ['分母', d], '↵',
      ['分子', n], '÷', ['分母', d], '=', [label, score]);
  }
  recorder(book, 'result')('分數越高，損失越小', '每張圖各 1 個 scalar',
    '兩個數都描述重疊程度。這裡分別算給你比較，沒有把兩種損失加在一起。',
    ['滿分', 1], '−', ['Dice', dice], '=', ['Dice Loss', 1-dice], '↵',
    ['滿分', 1], '−', ['IoU', iou], '=', ['IoU Loss', 1-iou]);
  return {book, y, p, ...scores, metrics: {'交集（格）': i, 'Dice Loss': 1-dice, 'IoU Loss': 1-iou}};
}

export function visual(key, {p, y, product, intersection}, fmt) {
  function mask(left, title, cells, color) {
    return `<g transform="translate(${left},0)"><text x="62" y="18" font-size="16" fill="#17314a" text-anchor="middle">${title}</text>
      ${cells.flat().map((v,k) => {
        const x = k%4*32, y = Math.floor(k/4)*32+31;
        return `<rect x="${x}" y="${y}" width="30" height="30" fill="#e6eff7"/>
          <rect x="${x}" y="${y}" width="30" height="30" fill="${color}" opacity="${v}"/>
          <text x="${x+15}" y="${y+20}" text-anchor="middle" font-size="14" fill="${v>.6?'#fff':'#17314a'}">${Math.round(100*v)}</text>`;
      }).join('')}</g>`;
  }
  return `<figure><svg viewBox="0 0 438 132" role="img" aria-label="人工標在第二欄，預測集中在第${p[0][1]>.5?'二':'三'}欄。交集約 ${fmt(intersection)} 格。">
    ${mask(3, '人工標記', y, '#14588c')}${mask(156, '模型預測', p, '#0d7069')}${mask(309, '重疊部分', product, '#b74b16')}
    <g font-size="20" text-anchor="middle" fill="#17314a"><text x="142" y="83">⊙</text><text x="296" y="83">=</text></g>
    </svg><figcaption>每格用百分比顯示，100 代表一整格。橘色越深，表示這格重疊越多。切換 A、B，觀察中間那條線的位置。</figcaption></figure>`;
}
