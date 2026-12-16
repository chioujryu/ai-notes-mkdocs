import {map, add, scale, mul, sum, recorder} from '../../../javascripts/lesson-math.js';
import {transactions} from '../bce-loss/model.js';

export function forward(variant = 'A') {
  const book = {};
  const run = transactions(book);
  const {y, pt, cost} = run;
  const gamma = variant === 'B' ? 0 : 2, alpha = .25;
  const gap = map(pt, v => 1 - v), factor = map(gap, v => v ** gamma);
  recorder(book, 'focus')('找出還差多少才到 1', '64×1',
    '逐格取次方。γ = 2 時，差距越小，平方後剩得越少。γ = 0 時，三筆都乘 1。',
    ['常數', 1], '−', ['pₜ', pt], '=', ['差距', gap], '↵',
    ['差距', gap], '^', ['γ', gamma], '=', ['難易倍率', factor]);

  const adjust = recorder(book, 'adjust');
  const no = map(y, v => 1 - v), pos = scale(y, alpha), neg = scale(no, 1 - alpha);
  const balance = add(pos, neg), weighted = mul(balance, cost), values = mul(weighted, factor);
  adjust('按類別挑出係數', '64×1', '同一類共用一個係數。這裡沿用 torchvision 的預設值，兩個算例的 α 完全相同。',
    ['常數', 1], '−', ['α', alpha], '=', ['1 − α', 1 - alpha], '↵',
    ['α', alpha], '×', ['y', y], '=', ['正例項', pos], '↵',
    ['1 − α', 1 - alpha], '×', ['1 − y', no], '=', ['負例項', neg], '↵',
    ['正例項', pos], '+', ['負例項', neg], '=', ['αₜ', balance]);
  adjust('把兩個倍率分開看', '64×1', '先乘類別係數，得到加權 BCE。接著乘上每筆自己的難易倍率，才是 Focal Loss。',
    ['αₜ', balance], '⊙', ['逐筆 BCE', cost], '=', ['加權 BCE', weighted], '↵',
    ['加權 BCE', weighted], '⊙', ['難易倍率', factor], '=', ['逐筆 FL', values]);

  const total = sum(values.flat()), mean = total / values.length, share = values[2][0] / total;
  const result = recorder(book, 'result');
  result('取三筆的平均', '64×1 → scalar', '這裡除以交易筆數。若選 sum，則停在總和。',
    'Σ', ['逐筆 FL', values], '=', ['總和', total], '↵',
    ['總和', total], '÷', ['筆數', values.length], '=', ['Focal', mean]);
  result('第三筆佔多少？', 'scalar', '將第三筆的代價除以總和。看佔比，就能分清楚哪筆相對變重要。',
    ['第三筆', values[2][0]], '÷', ['總和', total], '=', ['第三筆佔比', share]);
  return {...run, book, gamma, balance, factor, weighted, values, share,
    metrics: {'γ': gamma, '第三筆佔比': share, Focal: mean}};
}

export function visual(key, {weighted, values, gamma, share}, fmt) {
  if (key === 'opening') {
    const dots = Array.from({length:100}, (_, i) =>
      `<circle cx="${276+16*(i%10)}" cy="${36+16*Math.floor(i/10)}" r="5.6" fill="${i>=96?'#b74b16':'#b2ccdf'}"/>`).join('');
    return `<figure><svg viewBox="0 0 440 198" role="img" aria-label="左邊一萬筆交易，每格一百筆。放大最後一格，裡面有四筆詐欺。">
      <defs><pattern id="batch" width="16" height="16" patternUnits="userSpaceOnUse" x="8" y="28">
        <rect width="14" height="14" fill="#b2ccdf"/></pattern></defs>
      <g fill="#17314a" font-size="15"><text x="8" y="18">100 格 × 100 筆</text><text x="268" y="18">最後一格，放大看</text></g>
      <rect x="8" y="28" width="160" height="160" fill="url(#batch)"/>
      <rect x="152" y="172" width="14" height="14" stroke="#b74b16" stroke-width="2" fill="#ffebe1"/>
      <path d="M167 172L264 28V188L167 186" fill="#e6eff7" stroke="#14588c" stroke-dasharray="4 4"/>${dots}
      </svg><figcaption>假設 10,000 筆裡只有橘色的 4 筆是詐欺。最後四個點排在一起，方便你數。</figcaption></figure>`;
  }
  function bar(x, label, top) {
    const total = sum(x.flat());
    let start = 10;
    const segments = x.map(([v],i) => {
      const width = 420*v/total;
      const rect = `<rect x="${start}" y="${top+10}" width="${width}" height="18" fill="${['#14588c','#0d7069','#b74b16'][i]}"/>`;
      start += width;
      return rect;
    }).join('');
    return `<text x="10" y="${top}" fill="#17314a">${label}</text>${segments}
      <text x="430" y="${top}" fill="#b74b16" text-anchor="end">第三筆 ${(100*x[2][0]/total).toFixed(1)}%</text>`;
  }
  return `<figure><svg viewBox="0 0 440 116" role="img" font-size="15" aria-label="加權 BCE 和 Focal 的三筆代價佔比，第三筆在 Focal 佔 ${fmt(share)}">
      ${bar(weighted, '加權 BCE', 19)}${bar(values, 'Focal · γ = '+gamma, 77)}
    </svg><figcaption>每條都代表各自的總和。從左到右依序是第一筆、第二筆和橘色的第三筆。</figcaption></figure>`;
}
