import {map, scale, add, sum, project, recorder} from '../../../javascripts/lesson-math.js';

const image = [[0.8, -0.2], [0.2, -0.6]];
const noise = [[-0.4, 0.6], [0.6, -1]];
const w = [
  [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, -1],
  [-0.4, 0.8, 0.4, -0.4],
];
const bias = [[-0.4, 0.4, 0.6, -0.8]];
const full = '1×16×128×128';
const tile = (name, x) => [name, x, '1×1×2×2'];

export function forward(variant = 'A') {
  const t = variant === 'B' ? 0.75 : 0.25;
  const book = {};
  const mix = recorder(book, 'mix');
  const left = mix('留下多少原圖資訊？', full,
    '資料端的權重是 1 − t。把這個純量乘到原圖 latent 的每一格。',
    '1 −', ['t', t], '=', ['資料權重', 1-t], '↵',
    ['1 − t', 1-t], '×', tile('X₀', image), '=', tile('資料項', scale(image, 1-t)));
  const right = mix('加進多少雜訊？', full,
    '雜訊端的權重就是 t。這一步用同一份事先抽好的雜訊。',
    ['t', t], '×', tile('ε', noise), '=', tile('雜訊項', scale(noise, t)));
  const mixed = mix('兩項合成一個輸入', full,
    '把同一位置的數字相加，得到這個時間的 latent。',
    tile('資料項', left), '+', tile('雜訊項', right), '=', tile('Zₜ', add(left, right)));

  const features = recorder(book, 'features');
  const h = features('小模型直接讀這四格和時間', full + ' → 4096×1152',
    '先由左到右、由上到下排成一列，再接上 t。這裡以五個特徵代替大模型每個 patch 的 1152 維特徵。',
    tile('Zₜ', mixed), '→', ['攤平', [mixed.flat()]], '接上', ['t', t], '=', ['H', [[...mixed.flat(), t]]]);
  const head = recorder(book, 'head');
  const raw = project(head, '輸出每個位置的速度', '4096×1152 · 1152×64 → 4096×64', h, w, bias);
  const prediction = head('排回原來的位置', '4096×64 → ' + full,
    '同一個 patch 內，前兩個數放在上排，後兩個數放在下排。這一步只改形狀。',
    ['Y', raw], '→', tile('預測 v', [raw[0].slice(0, 2), raw[0].slice(2)]));

  const target = recorder(book, 'target')('終點減起點', full,
    '整段時間是 1。每格走過的距離保留正負號，除以 1 就是那一格的目標速度。',
    tile('ε', noise), '−', tile('X₀', image), '=', tile('目標 u', map(noise, (n,i,j) => n - image[i][j])));
  const error = recorder(book, 'error');
  const residual = error('預測比目標多了多少？', full,
    '同一格配同一格。正值代表預測偏大，負值代表預測偏小。',
    tile('預測 v', prediction), '−', tile('目標 u', target), '=', tile('殘差', map(prediction, (v,i,j) => v - target[i][j])));
  const squares = error('別讓正負誤差互相抵消', full,
    '逐格平方。速度剛好相同的位置，這一格就貢獻 0。',
    tile('殘差', residual), '⊙', tile('殘差', residual), '=', tile('平方誤差', map(residual, v => v*v)));
  const total = sum(squares.flat());
  const count = squares.flat().length;
  const mse = recorder(book, 'result')('每個速度分量占一份', full + ' → scalar',
    '加總所有格子的平方誤差，除以總元素數。這次只有一張圖、一個時間，權重設成 1。',
    'Σ', tile('平方誤差', squares), '=', ['平方和', total], '↵',
    ['平方和', total], '÷', ['元素數', count], '=', ['MSE', total / count]);
  return {
    book, mixed, prediction, target, squares, t,
    metrics: {'時間 t': t, '左上目標速度': target[0][0], '左上預測速度': prediction[0][0], MSE: mse},
  };
}

export function visual(key, run, fmt) {
  if (key === 'opening') {
    const x = 54 + 342 * run.t;
    const y = 55 + 96 * run.t;
    return `<figure><svg viewBox="0 0 450 207" fill="#17314a" font-size="16" role="img"
      aria-label="左上角的值從 0.8 線性降到負 0.4，現在為 ${fmt(run.mixed[0][0])}">
      <text x="12" y="22" font-weight="700">追蹤左上角的一個數</text>
      <path d="M54 40V169H409M54 119H409" stroke="#b4c7d8" fill="none"/>
      <g text-anchor="end" font-size="14"><text x="43" y="60">0.8</text><text x="43" y="124">0</text><text x="43" y="156">−0.4</text></g>
      <path d="M54 55L396 151" stroke="#14588c" stroke-width="3"/>
      <circle cx="54" cy="55" r="5" fill="#0d7069"/><circle cx="396" cy="151" r="5" fill="#14588c"/>
      <path d="M${x} ${y}V169" stroke="#b74b16" stroke-width="2" stroke-dasharray="4 3"/>
      <circle cx="${x}" cy="${y}" r="7" stroke="white" stroke-width="2" fill="#b74b16"/>
      <text text-anchor="middle" x="${x}" y="${y-19}" fill="#b74b16">${fmt(run.mixed[0][0])}</text>
      <text x="54" y="193" text-anchor="middle">原圖</text><text x="${x}" y="193" text-anchor="middle" fill="#b74b16">t = ${run.t}</text>
      <text x="396" y="193" text-anchor="middle">雜訊</text>
    </svg><figcaption>橘點是模型看到的位置。換個時間，橘點會移動。連接這對端點的斜率一直是 −1.2。</figcaption></figure>`;
  }
  const cells = run.squares.flat().map((v, i) => {
    const x = 7 + 226 * (i % 2), y = 6 + Math.floor(i / 2) * 76;
    return `<rect x="${x}" y="${y}" width="210" height="67" rx="3" fill="#b74b16" fill-opacity="${0.04+v}"/>
      <text x="${x+105}" y="${y+24}" font-size="14">${['左上','右上','左下','右下'][i]}</text>
      <text x="${x+105}" y="${y+50}" font-size="20" font-weight="600">${fmt(v)}</text>`;
  }).join('');
  return `<figure><svg viewBox="0 0 450 157" role="img" fill="#17314a" text-anchor="middle"
    aria-label="四個位置的平方誤差，依序為 ${run.squares.flat().map(v => fmt(v)).join('、')}">${cells}</svg>
    <figcaption>每格的平方誤差。切換時間時只看左上角，這個小模型在那裡拉開了兩次 MSE 的差距。</figcaption></figure>`;
}
