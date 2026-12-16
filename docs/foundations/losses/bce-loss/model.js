import {map, scale, add, mul, sum, project, recorder} from '../../../javascripts/lesson-math.js';

// BCEWithLogits keeps the tail small, even when sigmoid(z) rounds to 0 or 1.
const tail = z => Math.log1p(Math.exp(-Math.abs(z)));
export const binaryLoss = (z, y) => Math.max(z, 0) - z * y + tail(z);

// Lessons 2 and 3 use the same transactions, head and ground truth.
export function transactions(book, newDevice = false) {
  const x = [[2.09, 1], [0, 0], [.98, Number(newDevice)]];
  const w = [[1], [1.5]], b = [[-1.39]], y = [[1], [0], [1]];
  const shape = '64×1';
  const head = recorder(book, 'head');
  const z = project(head, '每筆交易拿到一個分數', '64×32 · 32×1 → 64×1', x, w, b);

  const probability = recorder(book, 'probability');
  const neg = scale(z, -1), exp = map(neg, Math.exp), den = map(exp, v => 1 + v);
  const p = map(den, v => 1 / v);
  probability('先算指數', shape, '逐格取負號，再算 e 的次方。每一列都是獨立的一筆交易。',
    ['z', z], '×', ['係數', -1], '=', ['−z', neg], '↵', 'exp', ['−z', neg], '=', ['e⁻ᶻ', exp]);
  probability('把分數換成 0 到 1', shape, '分母永遠大於 1。分數越高，指數項越小，p 就越大。',
    ['常數', 1], '+', ['e⁻ᶻ', exp], '=', ['分母', den], '↵',
    ['常數', 1], '÷', ['分母', den], '=', ['詐欺機率 p', p]);

  const truth = recorder(book, 'truth');
  const no = map(y, v => 1 - v), q = map(p, v => 1 - v);
  const pos = mul(y, p), negPart = mul(no, q), pt = add(pos, negPart);
  truth('把正常交易也算進來', shape, 'y = 1 代表詐欺。把標籤跟機率都從 1 扣掉，改看正常的那一面。',
    ['常數', 1], '−', ['y', y], '=', ['1 − y', no], '↵',
    ['常數', 1], '−', ['p', p], '=', ['1 − p', q]);
  truth('挑出給正確答案的機率', shape, '每列只會留下其中一邊。第二筆是正常交易，所以拿 1 − p。',
    ['y', y], '⊙', ['p', p], '=', ['詐欺項', pos], '↵',
    ['1 − y', no], '⊙', ['1 − p', q], '=', ['正常項', negPart], '↵',
    ['詐欺項', pos], '+', ['正常項', negPart], '=', ['pₜ', pt]);

  const loss = recorder(book, 'loss');
  const cost = map(z, (v,i) => binaryLoss(v, y[i][0]));
  loss('從機率讀出每筆代價', shape, 'ln 是自然對數。機率接近 1 時，取負對數接近 0。機率接近 0 時，代價急速上升。',
    'ln', ['pₜ', pt], '=', ['ln pₜ', map(pt, Math.log)], '↵',
    ['係數', -1], '×', ['ln pₜ', map(pt, Math.log)], '=', ['逐筆 BCE', cost]);
  return {x, y, z, p, pt, cost};
}

export function forward(variant = 'A') {
  const book = {};
  const run = transactions(book, variant === 'B');
  const {z, y, cost} = run;
  const stable = recorder(book, 'stable');
  const peak = map(z, v => Math.max(v, 0)), yz = mul(y, z), base = map(peak, (v,i) => v - yz[i][0]);
  const absolute = map(z, Math.abs), neg = scale(absolute, -1);
  const small = map(neg, Math.exp), den = map(small, v => v + 1), rem = map(z, tail);
  stable('改從原分數出發', '64×1', '同一個 BCE，換個算法。先保留 z 的正值部分，再扣掉 y ⊙ z。',
    'max(0, ·)', ['z', z], '=', ['正值部分', peak], '↵', ['y', y], '⊙', ['z', z], '=', ['yz', yz],
    '↵', ['正值部分', peak], '−', ['yz', yz], '=', ['第一項', base]);
  stable('讓指數永遠不超過 1', '64×1', '先取絕對值，再加負號。就算 z 是 1000，送進 exp 的也只會是 −1000。',
    'abs', ['z', z], '=', ['|z|', absolute], '↵', ['係數', -1], '×', ['|z|', absolute], '=', ['−|z|', neg],
    '↵', 'exp', ['−|z|', neg], '=', ['指數項', small]);
  stable('驗算兩條路', '64×1', '程式用 log1p(u) 算 ln(1 + u)，保留很小的 u。和上一段逐筆比對，答案相同。',
    ['常數', 1], '+', ['指數項', small], '=', ['和', den], '↵', 'ln', ['和', den], '=', ['第二項', rem],
    '↵', ['第一項', base], '+', ['第二項', rem], '=', ['逐筆 BCE', cost]);

  const extra = recorder(book, 'multi');
  const pair = project(extra, '第一筆，改問兩個問題', '64×32 · 32×2 → 64×2',
    [run.x[0]], [[1, 0], [0, 1]], [[-.09, -1]]);
  const labels = [[1, 1]], inverse = scale(pair, -1), e = map(inverse, Math.exp);
  const d = map(e, v => 1 + v), p = map(d, v => 1 / v), costs = map(p, v => -Math.log(v));
  extra('兩欄各有自己的分母', '64×2', '左欄估計詐欺，右欄估計拒付。每欄各算一次 sigmoid，機率加起來可以超過 1。',
    ['係數', -1], '×', ['z', pair], '=', ['−z', inverse], '↵',
    'exp', ['−z', inverse], '=', ['指數', e], '↵',
    ['常數', 1], '+', ['指數', e], '=', ['分母', d], '↵',
    ['常數', 1], '÷', ['分母', d], '=', ['機率', p]);
  extra('兩件事都發生了', '64×2', '兩個標籤都是 1，所以每欄直接取 p。若其中一欄是 0，那一欄就要取 1 − p。',
    ['y', labels], '⊙', ['機率', p], '=', ['pₜ', p], '↵',
    'ln', ['pₜ', p], '=', ['ln pₜ', map(p, Math.log)], '↵',
    ['係數', -1], '×', ['ln pₜ', map(p, Math.log)], '=', ['每欄代價', costs]);

  const total = sum(cost.flat()), mean = total / cost.length;
  const result = recorder(book, 'result');
  result('一批交易的平均代價', '64×1 → scalar',
    '每筆只有一個標籤。把三筆相加再除以 3，正常和詐欺都在分母裡。',
    'Σ', ['逐筆 BCE', cost], '=', ['總和', total], '↵',
    ['總和', total], '÷', ['筆數', cost.length], '=', ['BCE', mean]);
  const pairTotal = sum(costs[0]), multi = {z: pair, p, mean: pairTotal / 2};
  result('另外驗算雙標籤', '64×2 → scalar', '這次只拿第一筆來算，兩個問題各佔一格。這是另一個任務，分開報告。',
    'Σ', ['每欄代價', costs], '=', ['總和', pairTotal], '↵',
    ['總和', pairTotal], '÷', ['標籤格數', 2], '=', ['雙標籤 BCE', multi.mean]);
  return {book, ...run, multi, metrics: {'第三筆詐欺機率': run.p[2][0], '第三筆代價': cost[2][0], BCE: mean}};
}

export function visual(key, {x, p, y, cost}, fmt) {
  const final = key === 'final';
  const values = final ? cost : p;
  const rows = values.map(([v], i) => {
    const color = i === 2 ? '#b74b16' : '#14588c';
    const label = final ? fmt(v) : (100*v).toFixed(1) + '%';
    return `<g transform="translate(0 ${56+i*44})">
      <text x="6" y="5" fill="#17314a">${i+1}　${y[i][0] ? '詐欺' : '正常'}</text>
      <text x="98" y="5" fill="#17314a">${x[i][1] ? '新' : '舊'}</text>
      <rect x="141" y="-9" width="180" height="18" fill="#e6eff7"/>
      <rect x="141" y="-9" width="${180*v}" height="18" fill="${color}"/>
      <text x="432" y="5" fill="${color}" text-anchor="end">${label}</text>
    </g>`;
  }).join('');
  const title = final ? '逐筆 BCE（圖上刻度 0 至 1）' : '模型估計的詐欺機率';
  return `<figure><svg viewBox="0 0 440 170" role="img" aria-label="${title}，第三筆是詐欺，模型給它 ${(100*p[2][0]).toFixed(1)}% 的詐欺機率">
    <g fill="#17314a" font-size="15"><text x="6" y="20">編號與真相</text>
      <text x="90" y="20">裝置</text><text x="141" y="20">${title}</text>${rows}</g></svg>
    <figcaption>${final ? '三筆裡，第三筆的代價最大。BCE 沒有上限，這三筆剛好都在 1 以下。' :
    '切換 A、B，只有第三筆換裝置。三筆事後查證的結果都不變。'}</figcaption></figure>`;
}
