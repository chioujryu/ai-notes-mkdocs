// Layout in paper coordinates. A key such as "acc1.pw" jumps directly to one
// equation. A whole-layer link ("acc1") keeps the active operation in overview.
const ink = '#19334a', edge = '#47667f', active = '#b74b16';
const paper = '#fff', blue = '#e4effb', teal = '#ddf3ed', violet = '#f1ebfa';
const streams = [
  {id: 'acc', name: '加速度', length: 800, channels: 3, kernels: [64, 32]},
  {id: 'gyro', name: '陀螺儀', length: 800, channels: 3, kernels: [64, 32]},
  {id: 'audio', name: 'MFCC', length: 420, channels: 13, kernels: [8, 6]}
];
const first = {story:'start', input:'acc', pool:'acc', phone:'mul', merge:'concat',
  fc1:'mul', fc2:'mul', head:'mul', scores:'compare'};
let serial = 0;

function text(x, y, value, size = 14, weight = 600) {
  return `<text x="${x}" y="${y}" dy=".34em" font-size="${size}" font-weight="${weight}" fill="${ink}">${value}</text>`;
}

function drawing(step, operation) {
  const uid = 'mtcn-fig-' + ++serial;
  const panels = [], lines = [], nodes = [];
  function group(x, y, w, h) {
    panels.push(`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="4" fill="#f7fafc"
      stroke="${edge}" stroke-dasharray="5 4"/>`);
  }
  function arrow(path) {
    lines.push(`<path d="${path}" stroke="${edge}" fill="none" stroke-width="1.35"
      marker-end="url(#${uid}-tip)" stroke-linejoin="round"/>`);
  }
  function down(x, from, to) {
    arrow(`M${x} ${from}V${to-1.5}`);
  }
  function label(...args) {
    nodes.push(text(...args));
  }
  function box(key, cx, y, w, h, name, fill = paper, detail = '', context = '') {
    const [id, part] = key.split('.');
    const op = part || (step === id && operation) || first[id] || 'window';
    const selected = step === id && (!operation || operation === op);
    const x = cx - w / 2, cy = y + h / 2;
    const aria = [context, name, detail].filter(Boolean).join('，');
    nodes.push(`<a href="#${id}" data-target="${id}" data-op="${op}" aria-label="${aria}"${selected?' aria-current="step"':''}>
      <rect class="outline" x="${x}" y="${y}" width="${w}" height="${h}" rx="3" fill="${selected?'#ffedd2':fill}"
        stroke="${selected?active:edge}" stroke-width="${selected?3:1}"/>
      ${selected?`<path d="M${x+3} ${cy-5}l6 5-6 5Z" fill="${active}"/>`:''}
      ${text(cx, cy - (detail ? 9 : 0), name, w < 100 ? 13 : 14)}
      ${detail ? text(cx, cy+9, detail, 13, 500) : ''}
    </a>`);
  }
  function svg(title, description) {
    return `<svg xmlns="http://www.w3.org/2000/svg" id="${uid}" viewBox="0 0 360 492" width="100%"
       text-anchor="middle" role="group" aria-labelledby="${uid}-title" aria-describedby="${uid}-desc">
      <title id="${uid}-title">${title}</title>
      <desc id="${uid}-desc">${description}</desc>
      <defs><marker id="${uid}-tip" viewBox="0 0 8 8" refX="8" refY="4" orient="auto"
        markerUnits="userSpaceOnUse" markerWidth="7" markerHeight="7"><path d="M0 0L8 4 0 8Z" fill="${edge}"/></marker></defs>
      <style>
        #${uid}{display:block;font-family:Arial,"Microsoft JhengHei","PingFang TC",sans-serif}
        #${uid} a{cursor:pointer;text-decoration:none}
        #${uid} a:not([aria-current]):hover .outline{stroke:#10605f;stroke-width:2.5}
        #${uid} a:focus-visible .outline{stroke:${ink};stroke-width:3;stroke-dasharray:5 3}
      </style>
      ${panels.join('')}${lines.join('')}${nodes.join('')}
    </svg>`;
  }
  return {group, arrow, down, label, box, svg};
}

function layer(stream, index) {
  let {length: n, channels: c} = stream;
  for (const [i, k] of stream.kernels.entries()) {
    const t = Math.floor((n - k) / 2) + 1, f = 32 * (i + 1);
    if (i + 1 === index) return {n, c, k, t, f};
    n = t;
    c = f;
  }
}

function overview({group, box, down, svg}) {
  box('story', 180, 4, 346, 28, 'Multi-stream TCN　·　同一段 20 秒');
  group(5, 95, 264, 165);
  group(7, 312, 346, 137);
  streams.forEach((s, i) => {
    const x = 51 + i * 86;
    down(x, 32, 46);
    box('input.' + s.id, x, 46, 78, 40, s.name, paper, `${s.length} × ${s.channels}`);
    down(x, 86, 105);
    for (const l of [1, 2]) {
      const {t, f} = layer(s, l);
      const y = l === 1 ? 105 : 158;
      box(s.id+l, x, y, 78, 39, '卷積 ' + l, blue, `${t} × ${f}`, s.name);
      down(x, y+39, y+53);
    }
    box('pool.' + s.id, x, 211, 78, 39, 'GMP', teal, '1 × 64', s.name);
    down(x, 250, 271);
  });
  down(309, 32, 46);
  box('input.phone', 309, 46, 78, 40, '手機狀態', paper, '1 × 34');
  down(309, 86, 158);
  box('phone', 309, 158, 78, 39, 'FC 64', teal, '＋ ReLU');
  down(309, 197, 271);
  box('merge', 180, 271, 346, 32, 'Concat　·　四路各 64 維 → 256 維', teal);
  down(180, 303, 321);
  box('fc1', 180, 321, 318, 30, 'FC 1 ＋ ReLU　·　256 → 2048', violet);
  down(180, 351, 366);
  box('fc2', 180, 366, 318, 30, 'FC 2 ＋ ReLU　·　2048 → 1024', violet);
  down(180, 396, 412);
  box('head', 180, 412, 318, 30, 'FC ＋ Sigmoid　·　1024 → 51', violet);
  down(180, 442, 457);
  box('scores', 180, 457, 346, 30, '51 個標籤　·　比較兩次的分數');
  return svg('Multi-stream TCN 架構總圖',
    '加速度、陀螺儀和聲音各經兩層深度可分離卷積與全域最大池化。手機狀態經全連接層。四路串接後，經兩層共享網路及分類層輸出 51 個分數。');
}

function inputs({group, box, arrow, label, svg}) {
  box('story', 180, 5, 346, 40, '同一支手機　·　20 秒內的四路資料');
  group(22, 62, 334, 293);
  label(189, 80, '時間序列　[ 批次 × 時間 × 通道 ]', 13);
  group(22, 373, 334, 112);
  label(189, 392, '離散狀態　[ 批次 × 特徵 ]', 13);
  for (const [i, s] of streams.entries()) {
    const {n, c, k, t, f} = layer(s, 1);
    const y = 101 + i * 89;
    box('input.' + s.id, 104, y, 142, 60, s.name, paper, `1 × ${n} × ${c}`);
    box(s.id+'1', 276, y, 138, 60, '卷積 1 · k = ' + k, blue, `1 × ${t} × ${f}`, s.name);
    arrow(`M175 ${y+30}H205`);
    arrow(`M10 45V${y+30}H31`);
  }
  box('input.phone', 104, 412, 142, 60, '手機狀態', paper, '1 × 34');
  box('phone', 276, 412, 138, 60, 'FC ＋ ReLU', teal, '1 × 64');
  arrow('M10 45V442H31');
  arrow('M175 442H205');
  return svg('四種輸入與各自的第一層', '三路時序的取樣點數不必相等。手機狀態只有一列，不做時間卷積。');
}

function convolution({group, box, down, label, svg}, s, l) {
  const id = s.id+l;
  const {n, c, k, t, f} = layer(s, l);
  const title = `${s.name} · 第 ${l} 層卷積`;
  const previous = l === 1 ? 'input.' + s.id : s.id + '1.relu';
  const next = l === 1 ? s.id + '2.window' : 'pool.' + s.id;
  box(previous, 180, 5, 280, 36, `${s.name} · ${l===1?'原始輸入':'第 1 層輸出'}　${n} × ${c}`);
  down(180, 41, 73);
  group(9, 56, 342, 379);
  box(id+'.window', 180, 73, 298, 49, '滑動視窗　·　步幅 2', paper, `各通道的視窗矩陣　${t} × ${k}`);
  // Show the parallel channel paths before pointwise mixing.
  for (const x of [64, 180, 296]) down(x, 122, 161);
  label(119, 141, '通道 0', 12);
  label(238, 141, '…　' + (c-1), 12);
  box(id+'.dw', 180, 161, 298, 52, 'Depthwise Conv　·　各自卷積', blue,
    `核 ${k} × ${c}　→　輸出 ${t} × ${c}`);
  down(180, 213, 235);
  box(id+'.pw', 180, 235, 298, 52, 'Pointwise Conv　·　混合通道', teal,
    `${t} × ${c}　·　${c} × ${f}　→　${t} × ${f}`);
  down(180, 287, 309);
  box(id+'.bias', 180, 309, 298, 45, '加上偏置　·　每個通道一個值', paper, `${t} × ${f}　＋　[${f}]`);
  down(180, 354, 376);
  box(id+'.relu', 180, 376, 298, 45, 'ReLU　·　負數歸零', paper, `1 × ${t} × ${f}`);
  down(180, 421, 450);
  box(next, 180, 450, 280, 36, l===1 ? '第 2 層卷積　·　k = '+s.kernels[1] : '全域最大池化　·　1 × 64', l===1 ? blue : teal);
  return svg(title, '同一層裡先分通道沿時間卷積，接著混合通道、加偏置並通過 ReLU。');
}

function fusion({group, box, arrow, down, label, svg}) {
  group(4, 5, 332, 277);
  label(170, 25, '沿時間軸取最大值　·　保留 64 個通道', 13);
  streams.forEach((s, i) => {
    const y = 48 + i*80;
    const {t, f} = layer(s, 2);
    box(s.id+'2.relu', 80, y, 130, 56, s.name+' · 第 2 層', blue, `1 × ${t} × ${f}`);
    arrow(`M145 ${y+28}H184`);
    box('pool.'+s.id, 255, y, 138, 56, 'Global Max', teal, '1 × 64', s.name);
    arrow(`M324 ${y+28}H348V393H329`);
  });
  box('input.phone', 80, 298, 130, 56, '手機狀態', paper, '1 × 34');
  arrow('M145 326H184');
  box('phone.relu', 255, 298, 138, 56, 'FC ＋ ReLU', teal, '1 × 64');
  arrow('M324 326H348V393H329');
  box('merge', 170, 369, 314, 48, 'Concat　·　沿特徵軸串接', teal, '64 ＋ 64 ＋ 64 ＋ 64　→　256');
  down(170, 417, 439);
  box('fc1.mul', 170, 439, 314, 47, '共享全連接層 1', violet, '1 × 256　→　1 × 2048');
  return svg('池化與四路融合', '三路各自取時間最大值，和手機狀態的 64 維向量依序串接。');
}

const projections = {
  phone: ['手機狀態', 34, 64, 'input.phone', '離散狀態', 'merge', '四路串接　·　256 維'],
  fc1: ['共享全連接層 1', 256, 2048, 'merge', '四路串接', 'fc2.mul', '共享全連接層 2　·　1024 維'],
  fc2: ['共享全連接層 2', 2048, 1024, 'fc1.relu', '第 1 層輸出', 'head.mul', '分類層　·　51 個標籤'],
  head: ['分類層', 1024, 51, 'fc2.relu', '第 2 層輸出', 'scores', '比較 51 個標籤的分數']
};

function projection({group, box, down, label, svg}, id) {
  const [title, n, f, previous, source, next, result] = projections[id];
  const classifier = id === 'head';
  const activation = classifier ? 'Sigmoid　·　各算各的分數' : 'ReLU　·　負數歸零';
  box(previous, 180, 5, 280, 47, source, paper, `1 × ${n}`);
  down(180, 52, 111);
  group(9, 75, 342, 331);
  label(90, 91, title, 13);
  box(id+'.mul', 180, 111, 298, 63, '矩陣相乘　·　X ⋅ W', id === 'phone' ? teal : violet,
    `1 × ${n}　·　${n} × ${f}　→　1 × ${f}`);
  down(180, 174, 215);
  box(id+'.bias', 180, 215, 298, 63, '加上偏置　·　X ⋅ W ＋ b', paper, `1 × ${f}　＋　[${f}]`);
  down(180, 278, 319);
  box(id+(classifier ? '.sigmoid' : '.relu'), 180, 319, 298, 63, activation, teal, `1 × ${f}`);
  down(180, 382, 436);
  box(next, 180, 436, 280, 49, result);
  return svg(title+'與輸出', `${source}經過 ${n} 到 ${f} 維的線性投影，加上偏置後使用 ${classifier?'Sigmoid':'ReLU'}。`);
}

export function figure(id, op, full = false) {
  const d = drawing(id, op || first[id] || 'window');
  if (full || id === 'story') return overview(d);
  if (id === 'input') return inputs(d);
  if (id === 'pool' || id === 'merge') return fusion(d);
  if (id === 'scores' || projections[id]) return projection(d, id === 'scores' ? 'head' : id);
  return convolution(d, streams.find(s => s.id === id.slice(0,-1)), Number(id.at(-1)));
}
