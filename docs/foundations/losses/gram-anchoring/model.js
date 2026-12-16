import {map, mm, sum, tr, recorder} from '../../../javascripts/lesson-math.js';

const anchor = [[5, 0], [4, 3], [-3, 4], [-5, 0]];
const patchShape = '256×4096';
const gramShape = '256×256';

function normalized(log, name, features) {
  const squared = map(features, x => x*x);
  const totals = squared.map(row => [sum(row)]);
  const length = map(totals, Math.sqrt);
  log(name + ' · 每個 patch 的長度', '256×4096 → 256×1',
    '先把特徵逐格平方，每列加總後再開根號。每一列都會得到自己的長度。',
    ['特徵', features], '²', '=', ['逐格平方', squared], '↵',
    'Σ', ['逐格平方', squared], '=', ['列和', totals], '↵',
    '√', ['列和', totals], '=', ['長度', length]);
  const denominator = map(length, x => Math.max(x, 1e-12));
  return log(name + ' · 縮成單位向量', patchShape,
    '分母取長度與 10⁻¹² 之中較大的值，避免除以 0。讓每一列各自除以自己的分母。',
    ['特徵', features], '÷', ['分母', denominator], '=',
    ['Z', map(features, (v,i) => v / denominator[i][0])]);
}

function similarities(book, id, name, z) {
  const log = recorder(book, id);
  const transposed = log(name + ' · 轉置', '256×4096 → 4096×256',
    '把每個 patch 的向量從橫列改排成直欄，順序仍是左上、右上、左下、右下。',
    ['Z', z], 'ᵀ', '=', ['Zᵀ', tr(z)]);
  const gram = log(name + ' · 所有 patch 兩兩比較', '256×4096 · 4096×256 → 256×256',
    '每一列和每一欄都代表一個 patch。正規化後做內積，就得到兩個方向的餘弦相似度。',
    ['Z', z], '·', ['Zᵀ', transposed], '=', ['G', mm(z, transposed)]);
  book[id].at(-1).unitWidth = 4096;
  return gram;
}

function positive(log, name, g) {
  return log(name + ' · 留下正的相似度', gramShape,
    '逐格取 max(Gᵢⱼ, 0)。負數改成 0，原本的 0 和正數保持不變。',
    'max(', ['G', g], ',', ['下限', 0], ')', '=', ['G⁺', map(g, v => Math.max(v, 0))]);
}

export function forward(variant = 'A') {
  const features = [[0, 2], variant === 'B' ? [-4, -3] : [-6, 8], [-4, -3], [0, -3]];
  const book = {};
  const norm = recorder(book, 'norm');
  const zt = normalized(norm, '教師', anchor);
  const zs = normalized(norm, '學生', features);
  const gt = similarities(book, 'teacher', '教師', zt);
  const gs = similarities(book, 'student', '學生', zs);
  const clip = recorder(book, 'clip');
  const teacher = positive(clip, '教師', gt);
  const student = positive(clip, '學生', gs);
  const error = recorder(book, 'error');
  const diff = error('逐格比較兩張關係表', gramShape,
    '固定同一對 patch，拿學生的相似度減去教師的相似度。負值代表學生把這一對看得比較不像。',
    ['學生 G⁺', student], '−', ['教師 G⁺', teacher], '=',
    ['差', map(student, (v,i,j) => v - teacher[i][j])]);
  const squares = error('逐格平方', gramShape,
    '相似度偏高、偏低都要計入。把差乘以它自己，就能把兩種誤差放在一起算。',
    ['差', diff], '⊙', ['差', diff], '=', ['平方誤差', map(diff, v => v*v)]);
  const total = sum(squares.flat()), count = squares.flat().length;
  const loss = recorder(book, 'result')('把整張表平均', '256×256 → scalar',
    '包含對角線和上下兩個三角形。把每一格的平方誤差加起來，再除以整張表的格數。',
    'Σ', ['平方誤差', squares], '=', ['總和', total], '↵',
    ['總和', total], '÷', ['格數', count], '=', ['Gram loss', total / count]);
  return {book, teacher, student, squares, metrics: {
    '學生 ①↔②': student[0][1], '學生 ②↔③': student[1][2], 'Gram loss': loss,
  }};
}

function heatmap(table, x, name) {
  const labels = table.map((_, i) => `
    <text x="${48+i*39}" y="49">${i+1}</text>
    <text x="12" y="${81+i*39}">${i+1}</text>`).join('');
  const cells = table.flatMap((row, i) => row.map((value, j) => `
    <g transform="translate(${29+j*39} ${56+i*39})">
      <rect width="37" height="37" rx="2" fill="${value < 0.5 ? '#e6eff7' : value < 0.7 ? '#0d7069' : value < 0.9 ? '#14588c' : '#17314a'}"/>
      <text x="18.5" y="24" fill="${value < 0.5 ? '#17314a' : 'white'}">${value.toFixed(1)}</text>
    </g>`)).join('');
  return `<g transform="translate(${x} 0)" text-anchor="middle" font-size="15">
    <text x="105" y="21" font-weight="700" font-size="17">${name}</text>${labels}${cells}</g>`;
}

export function visual(key, run, fmt) {
  const {teacher, student} = run;
  if (key !== 'opening') {
    const caption = `顏色越深，兩個區塊越相像。看第 2 列第 3 欄，教師給 ${fmt(teacher[1][2])}，學生給 ${fmt(student[1][2])}。格內保留一位小數。`;
    return `<figure><svg role="img" aria-label="教師和學生的相似度熱圖。${caption}" viewBox="0 0 424 217" fill="#17314a">
      ${heatmap(teacher, 6, '教師 G⁺') }${heatmap(student, 222, '學生 G⁺')}
      </svg><figcaption>${caption}</figcaption></figure>`;
  }
  const windows = [38, 74, 123, 159].map(x =>
    `<rect x="${x}" y="129" width="26" height="23" rx="3" fill="#17314a" stroke="#fee3af" stroke-width="2"/>`).join('');
  const markers = [[22,22], [202,22], [22,200], [202,200]].map(([x,y], i) =>
    `<circle cx="${x}" cy="${y}" r="14" fill="#17314a"/><text x="${x}" y="${y+5}" text-anchor="middle" fill="white">${i+1}</text>`).join('');
  return `<figure><svg viewBox="0 0 450 228" role="img" aria-label="天空和列車各占兩格。學生判斷右上方天空與左下車身的相似度為 ${fmt(student[1][2])}" font-size="16" fill="#17314a">
    <rect x="2" y="2" width="220" height="220" fill="#cce8f6"/>
    <circle cx="155" cy="38" r="20" fill="#ffd080"/>
    <path d="M28 78Q30 63 47 64Q59 32 81 58Q100 53 105 78ZM130 94Q135 81 151 82Q160 60 180 80Q197 75 204 94Z" fill="white"/>
    <path d="M2 121Q2 112 19 112H222V188H2Z" fill="#b74b16"/>
    <path d="M2 163H222" stroke="#fee3af" stroke-width="10"/>
    <path d="M2 184H222M2 202H222" stroke="#17314a" stroke-width="4"/>
    <circle cx="64" cy="192" r="10"/><circle cx="160" cy="192" r="10"/>${windows}
    <path d="M112 2V222M2 112H222" stroke="#17314a" stroke-dasharray="5 4" stroke-width="2"/>
    ${markers}
    <g transform="translate(244 0)">
      <text y="34" font-size="17" font-weight="700">學生眼中的第 2 格</text>
      <text y="79">與天空 ① 的相似度</text>
      <text y="110" fill="#14588c" font-size="22">${fmt(student[1][0])}</text>
      <text y="159">與車身 ③ 的相似度</text>
      <text y="190" fill="#b74b16" font-size="22">${fmt(student[1][2])}</text>
    </g></svg><figcaption>把這張圖分為四塊。試著切換 A 和 B，看看第 2 格跟哪一格比較像。右邊顯示本課算完、負值歸零後的相似度。</figcaption></figure>`;
}
