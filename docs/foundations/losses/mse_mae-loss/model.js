import {map, scale, mul, sum, project, recorder} from '../../../javascripts/lesson-math.js';

export function huber(r, delta) {
  return Math.abs(r) < delta ? r*r/2 : delta*(Math.abs(r)-delta/2);
}

export function forward(variant = 'A') {
  const x = [[2, 2], [4, 4], [5, 4]], w = [[3], [1]], b = [[5]];
  const y = [[12], [23], [variant === 'B' ? 34 : 24]];
  const book = {};
  const pred = project(recorder(book, 'head'), '每張訂單預估幾分鐘', '64×16 · 16×1 → 64×1', x, w, b);
  const errors = map(pred, (v,i) => v - y[i][0]);
  recorder(book, 'error')('逐筆扣掉實際時間', '64×1',
    '早到一分鐘代表預估比實際多一分鐘，所以第一筆誤差是正的。第二筆負號表示客人等得比預期久。',
    ['預測 ŷ', pred], '−', ['實際 y', y], '=', ['誤差 r', errors]);
  const square = mul(errors, errors), absolute = map(errors, Math.abs);
  recorder(book, 'square')('同一格自己乘自己', '64×1', '兩分鐘的誤差變成 4 分鐘²。正負號都消失了。',
    ['r', errors], '⊙', ['r', errors], '=', ['r²', square]);
  recorder(book, 'absolute')('把時間差換成距離', '64×1', '只保留差了幾分鐘，不管早到或晚到。',
    'abs', ['r', errors], '=', ['|r|', absolute]);

  const delta = 2, small = map(absolute, v => Number(v < delta));
  const quadratic = scale(square, .5), shifted = map(absolute, v => v - delta/2);
  const linear = scale(shifted, delta), losses = map(errors, v => huber(v, delta));
  const piece = recorder(book, 'huber');
  piece('先選要走哪一條', '64×1', '把每筆的絕對誤差跟 δ 比。1 選平方段，0 選直線段。剛好等於 δ 的放直線段。',
    ['|r|', absolute], '<', ['δ', delta], '→', ['選平方段', small]);
  piece('平方段的候選值', '64×1', '直接沿用前面算好的平方，再除以 2。稍後只取記號為 1 的那些格。',
    ['r²', square], '÷', ['常數', 2], '=', ['平方段', quadratic]);
  piece('直線段的候選值', '64×1', '先減去 δ 的一半，再乘上 δ。若有負值，代表那格離 0 太近，選擇時會被排除。',
    ['δ', delta], '÷', ['常數', 2], '=', ['半個 δ', delta/2], '↵',
    ['|r|', absolute], '−', ['半個 δ', delta/2], '=', ['平移後', shifted], '↵',
    ['δ', delta], '×', ['平移後', shifted], '=', ['直線段', linear]);
  piece('每列只挑一個值', '64×1', '從上到下看記號。第二筆剛好差兩分鐘，兩條公式都會給 2。',
    ['選平方段', small], '?', ['平方段', quadratic], '或', ['直線段', linear], '→', ['逐筆 Huber', losses]);

  const finish = recorder(book, 'result');
  const metrics = {};
  for (const [name, label, values] of [['MSE','平方',square], ['MAE','絕對值',absolute], ['Huber','分段代價',losses]]) {
    const total = sum(values.flat()), mean = total / values.length;
    metrics[name] = mean;
    finish(name+' 的平均', '64×1 → scalar', '三張訂單各出一個數，把'+label+'加起來，除以訂單數。',
      'Σ', [label, values], '=', ['總和', total], '↵',
      ['總和', total], '÷', ['訂單數', values.length], '=', [name, mean]);
  }
  return {book, pred, y, errors, delta, metrics};
}

export function visual(key, {pred, y, delta}) {
  if (key === 'opening') {
    const rows = pred.map(([v],i) => {
      const actual = y[i][0];
      return `<g transform="translate(0 ${52+43*i})">
        <text x="8" y="5" fill="#17314a">第 ${i+1} 單</text>
        <path d="M81 0H412" stroke="#ccdceb" stroke-width="2"/>
        <path d="M${81+9*v} 0H${81+9*actual}" stroke="#b74b16" stroke-width="5"/>
        <path d="M${81+9*v} -11v22" stroke="#14588c" stroke-width="3"/>
        <circle cx="${81+9*actual}" cy="0" r="5" fill="#b74b16"/>
        <text x="${81+9*v-8}" y="-8" text-anchor="end" fill="#14588c">${v}</text>
        <text x="${81+9*actual+7}" y="18" fill="#b74b16">${actual}</text>
      </g>`;
    }).join('');
    return `<figure><svg viewBox="0 0 440 168" role="img" font-size="15" aria-label="預計送達需 13、21、24 分鐘，實際耗時 12、23、${y[2][0]} 分鐘">
      <text x="8" y="18" fill="#17314a">外送時間（分鐘）</text>
      <text x="246" y="18" fill="#14588c">┃ 預估</text><text x="342" y="18" fill="#b74b16">● 實際</text>${rows}</svg>
      <figcaption>三張訂單，切換 A、B 只會改變第三單實際花的時間。藍線代表下單時看到的預估。</figcaption></figure>`;
  }
  const curves = [
    ['平方', '#14588c', r => r*r, 19],
    ['絕對值', '#0d7069', Math.abs, 86],
    ['Huber', '#b74b16', r => huber(r, delta), 167]
  ];
  const paths = curves.map(([name, color, fn, x]) => {
    const points = Array.from({length:101}, (_,k) => (44+3.6*k)+','+(211-7*fn(k/10-5)));
    return `<text x="${x}" y="17" fill="${color}">${name}</text><polyline points="${points.join(' ')}" stroke="${color}" fill="none" stroke-width="2.6"/>`;
  }).join('');
  return `<figure><svg viewBox="0 0 440 252" role="img" font-size="14" aria-label="逐筆代價曲線。平方往上彎，絕對值是 V 字，Huber 在正負兩分鐘之外轉成直線。">
    <path d="M44 36H404M44 141H404M44 211H404" fill="none" stroke="#b2ccdf"/>
    <path d="M224 34V211" stroke="#17314a"/><path d="M152 34V211M296 34V211" stroke="#b74b16" stroke-dasharray="4 4"/>
    <g fill="#17314a" text-anchor="middle"><text x="22" y="41">25</text><text x="22" y="146">10</text>
      <text x="44" y="231">−5</text><text x="152" y="231">−2</text><text x="224" y="231">0</text>
      <text x="296" y="231">2</text><text x="404" y="231">5</text><text x="342" y="17">誤差 r（分鐘）</text></g>
    ${paths}</svg><figcaption>橫軸只畫出前後五分鐘，縱軸是各公式的逐筆數值。看橘線怎麼在兩條虛線處接上直線。各種代價的單位不盡相同。</figcaption></figure>`;
}
