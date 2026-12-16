import {mm, map, mul, sum, sigmoid, softmax, recorder} from '../../../javascripts/lesson-math.js';

const output = [[1, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]];
// Token ids 0 可以, 1 退票, 2 不行, 3 EOS. The masked slot uses a safe gather index.
const labels = [[0, 1, 3], [2, 3, 0]];
const mask = [[1, 1, 1], [1, 1, 0]];
const rowTotals = x => x.map(row => [sum(row)]);

function states(first, continuation) {
  return [
    [first, 0, 0], [0, continuation, 0], [0, 0, continuation],
    [first, 0, 0], [0, 0, 1], [0, 0, 0],
  ];
}

function pairScores(name, h, {head, prob, pick, totals}) {
  const logits = head(name + ' · 詞彙投影', '256×1536 · 1536×151936 → 256×151936',
    '上三列對應選中的回答，下三列對應落選的回答。四欄依序是「可以、退票、不行、EOS」。',
    ['H', h], '·', ['W', output], '=', ['Z', mm(h, output)]);
  const p = softmax(prob, name, '256×151936', logits);
  const selected = pick(name + ' · 挑出實際接上的詞', '2×128×151936 → 2×128',
    '用詞號當欄索引，從 0 開始。P 每三列還原成一句，先替補位取第 0 欄。',
    ['P', p], 'gather', ['詞號', labels], '=', ['選出的 P', map(labels, (id,i,j) => p[3*i+j][id])]);
  const lp = map(selected, Math.log);
  const kept = pick(name + ' · 只讓有效位置計分', '2×128',
    '先取自然對數，才乘遮罩 M。若先把機率乘成 0，再取 ln 就會出錯。',
    'ln', ['選出的 P', selected], '=', ['ln P', lp], '↵',
    ['ln P', lp], '⊙', ['M', mask], '=', ['有效分數', mul(lp, mask)]);
  const scores = totals(name + ' · 合成兩句話的分數', '2×128 → 2×1',
    '逐列相加。上面是「可以退票」，下面是「不行」。',
    'Σ', ['有效分數', kept], '=', ['句分數', rowTotals(kept)]);
  return {scores, first: p[0]};
}

// Stable -log(sigmoid(margin)), including when sigmoid would round to zero.
export function preferenceLoss(margin) {
  return Math.max(-margin, 0) + Math.log1p(Math.exp(-Math.abs(margin)));
}

function pairLoss(log, name, margin, symbol) {
  const likelihood = sigmoid(margin);
  const exp = Math.exp(-margin);
  return log(name + ' · 把差距換成損失', '1 對 → scalar',
    '先把差距送入 Sigmoid，再取負對數。這批只有一對，平均後仍是這個值。',
    'exp(−', [symbol, margin], ')', '=', ['指數', exp], '↵',
    '1 +', ['指數', exp], '=', ['分母', 1 + exp], '↵',
    '1 ÷', ['分母', 1 + exp], '=', ['σ(' + symbol + ')', likelihood],
    '↵', '−ln', ['σ(' + symbol + ')', likelihood], '=', [name, preferenceLoss(margin)]);
}

export function forward(variant = 'A') {
  const book = {};
  const log = Object.fromEntries(['head', 'prob', 'pick', 'totals'].map(id => [id, recorder(book, id)]));
  const policy = pairScores('目前模型', states(variant === 'B' ? -1 : 1, 2), log);
  const ref = pairScores('參考模型', states(0, 1), log);
  const dpo = recorder(book, 'dpo');
  const relative = dpo('每句相對於參考模型的變化', '2×1',
    '兩列各自相減。正值代表這句話在目前模型下更容易出現。',
    ['目前', policy.scores], '−', ['參考', ref.scores], '=',
    ['變化', map(policy.scores, (v,i) => v - ref.scores[i][0])]);
  const gap = relative[0][0] - relative[1][0];
  const u = dpo('選中的回答多進步了多少？', '2×1 → 1 對',
    '先算選中減落選，再用 β = 0.1 縮放，得到 DPO 的輸入 u。',
    ['選中變化', relative[0][0]], '−', ['落選變化', relative[1][0]], '=', ['Δ', gap],
    '↵', ['β', 0.1], '×', ['Δ', gap], '=', ['u', 0.1 * gap]);

  const simpo = recorder(book, 'simpo');
  const lengths = rowTotals(mask);
  const means = simpo('每句各除以自己的有效長度', '2×128 → 2×1',
    '從 M 算出有效詞數。拿目前模型的句分數除以各自的詞數，就能比較每一步的平均表現。',
    'Σ', ['M', mask], '=', ['長度', lengths], '↵',
    ['目前', policy.scores], '÷', ['長度', lengths], '=',
    ['每詞平均', map(policy.scores, (v,i) => v / lengths[i][0])]);
  const delta = means[0][0] - means[1][0];
  const v = simpo('加一道希望跨過的門檻', '2×1 → 1 對',
    '先用 β = 2 放大每詞平均的差距，最後扣掉 γ = 1。剛好打平門檻時，v = 0。',
    ['選中平均', means[0][0]], '−', ['落選平均', means[1][0]], '=', ['δ', delta],
    '↵', ['β', 2], '×', ['δ', delta], '=', ['縮放', 2 * delta],
    '↵', ['縮放', 2 * delta], '−', ['γ', 1], '=', ['v', 2 * delta - 1]);
  const result = recorder(book, 'result');
  const metrics = {
    '選中回答 ln P': policy.scores[0][0], '落選回答 ln P': policy.scores[1][0],
    DPO: pairLoss(result, 'DPO', u, 'u'), SimPO: pairLoss(result, 'SimPO', v, 'v'),
  };
  return {book, metrics, policy, ref, margins: [u, v]};
}

export function visual(key, run, fmt) {
  const {policy, margins} = run;
  const opening = key === 'opening';
  const values = opening ? [policy.first[0], policy.first[2]] : margins.map(sigmoid);
  const labels = opening ? ['可以', '不行'] : ['DPO', 'SimPO'];
  const title = opening ? '客服機器人會先說哪個詞？' : '選中回答的偏好分數 σ';
  const caption = opening
    ? '只看開頭。把 A 切成 B，兩個詞的機率對調。還有兩欄「退票」和 EOS，所以這兩條加起來不到 1。'
    : '虛線是 0.5。在 DPO，過線代表相對於參考模型更偏好選中回答。在 SimPO，過線代表超過設定的差距門檻。';
  const bars = values.map((value, i) => `
    <text x="9" y="${65+i*48}">${labels[i]}</text>
    <rect x="75" y="${49+i*48}" width="238" height="19" fill="#e6eff7"/>
    <rect x="75" y="${49+i*48}" width="${238*value}" height="19" fill="${i ? '#b74b16' : '#0d7069'}"/>
    <text x="430" y="${65+i*48}" text-anchor="end">${fmt(value)}</text>`).join('');
  return `<figure><svg viewBox="0 0 440 153" role="img" aria-label="${title}，${labels[0]} ${fmt(values[0])}，${labels[1]} ${fmt(values[1])}"
    fill="#17314a" font-size="16"><text x="9" y="22" font-weight="700">${title}</text>
    ${bars}<path d="M194 39V124" stroke="#17314a" stroke-width="1.5" stroke-dasharray="4 3"/>
    <g text-anchor="middle" font-size="14"><text x="75" y="142">0</text><text x="194" y="142">0.5</text><text x="313" y="142">1</text></g>
    </svg><figcaption>${caption}</figcaption></figure>`;
}
