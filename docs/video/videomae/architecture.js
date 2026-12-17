// All tensor sizes in the diagrams omit the singleton batch dimension.
const ink = '#183448', wire = '#496375', accent = '#b2460b';
const blue = '#dfecfa', mint = '#dff2ea', sand = '#f8efdb', lilac = '#eeeafa', paper = '#fff';
let serial = 0;

// Keep marker and label ids local when overview, detail and transfer drawings coexist.
function drawing(step, op) {
  const id = 'vmae-fig-' + ++serial;
  const shapes = [];
  function text(x, y, label, size = 15, weight = 600, align = 'middle') {
    shapes.push(`<text x="${x}" y="${y}" dy=".34em" text-anchor="${align}" font-size="${size}" font-weight="${weight}">${label}</text>`);
  }
  function arrow(d, dashed = false) {
    shapes.push(`<path d="${d}" fill="none" stroke="${wire}" stroke-width="1.45"
      ${dashed ? 'stroke-dasharray="4 3"' : ''} marker-end="url(#${id}-tip)"/>`);
  }
  function rect(x, y, w, h, fill, active = false) {
    shapes.push(`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="3"
      fill="${active ? '#fff0d9' : fill}" stroke="${active ? accent : wire}" stroke-width="${active ? 3 : 1.15}"/>`);
  }
  // In overview key is a chapter. In detail it is a sub-operation of step.
  function box(key, x, y, w, h, fill, name, detail = '') {
    const chapter = op ? step : key;
    const active = key && key === (op || step);
    const label = [name, detail].filter(Boolean).join('，');
    if (key) {
      shapes.push(`<a href="#${chapter}" data-step="${chapter}"${op ? ' data-op="' + key + '"' : ''}
        aria-label="${label}"${active ? ' aria-current="step"' : ''}>`);
    }
    rect(x, y, w, h, fill, active);
    const cy = y + h / 2;
    if (active) shapes.push(`<path d="M${x+4} ${cy-5}l6 5 -6 5Z" fill="${accent}"/>`);
    if (op) {
      text(x + 17, cy, name, 15, 600, 'start');
      text(x + w - 10, cy, detail, 14, 500, 'end');
    } else {
      text(x + w/2, cy - (detail ? 9 : 0), name, w < 118 ? 14 : 15);
      if (detail) text(x + w/2, cy+9, detail, w < 118 ? 13 : 14, 500);
    }
    if (key) shapes.push('</a>');
  }
  function svg(title, description, view = '360 648') {
    return `<svg xmlns="http://www.w3.org/2000/svg" id="${id}" width="100%" viewBox="0 0 ${view}"
      role="${step ? 'group' : 'img'}" aria-labelledby="${id}-title" aria-describedby="${id}-desc" fill="${ink}">
      <title id="${id}-title">${title}</title>
      <desc id="${id}-desc">${description}</desc>
      <defs><marker id="${id}-tip" viewBox="0 0 8 8" refX="8" refY="4" orient="auto"
        markerUnits="userSpaceOnUse" markerWidth="7" markerHeight="7">
        <path d="M0 0L8 4 0 8Z" fill="${wire}"/></marker></defs>
      <style>
        #${id}{display:block;background:#fff;font-family:Arial,"Microsoft JhengHei","PingFang TC",sans-serif}
        #${id} a{cursor:pointer;text-decoration:none;fill:${ink}}
        #${id} a:not([aria-current]):hover rect{stroke:#007368;stroke-width:2.5}
        #${id} a:focus-visible rect{stroke-width:3;stroke-dasharray:5 3}
      </style>
      ${shapes.join('')}
    </svg>`;
  }
  return {box, text, arrow, rect, shapes, svg};
}

function overview({box, arrow, text, rect, shapes, svg}) {
  // The rightmost line bypasses the network. Only the loss uses the target.
  arrow('M118 28H138');
  arrow('M176 50V62H117V72');
  arrow('M304 50V62H348V562H338', true);
  box('story', 8, 6, 110, 44, paper, '投籃影片', 'RGB');
  box('input', 140, 6, 212, 44, blue, '取樣、裁切與標準化', '3 × 16 × 224 × 224');
  box('tube', 8, 74, 218, 38, blue, '時空切塊　2 × 16 × 16');
  // A 4×4 crop (rows 1–4, columns 3–6) from the seed-42 mask.
  // The two visible cells are spatial indices 17 and 47 at every time.
  shapes.push('<g><title>遮罩局部放大，空間編號 17 與 47 在每個時間片都可見</title>');
  for (let i = 2; i >= 0; --i) {
    shapes.push(`<g transform="translate(${244 + 12*i} ${102 - 10*i})">
      <rect width="60" height="60" fill="#e8eef1" stroke="${wire}"/>
      <path d="M0 15H60M0 30H60M0 45H60M15 0V60M30 0V60M45 0V60" stroke="#a5b9c7" fill="none"/>
      <path d="M0 0h15v15H0ZM30 30h15v15H30Z" fill="#27786d"/></g>`);
  }
  shapes.push('</g>');
  text(286, 180, '遮罩局部', 13);
  text(286, 198, '沿時間重複', 13);
  for (const [y, next] of [[112,129], [167,184], [220,237], [276,291],
                           [345,361], [396,416], [455,470], [522,540], [584,602]]) {
    arrow(`M117 ${y}V${next - 2}`);
  }
  box('project', 8, 129, 218, 38, blue, 'Conv3D　1568 × 768');
  box('pos', 8, 184, 218, 36, blue, '加上位置編碼');
  box('mask', 8, 237, 218, 39, sand, 'Tube Masking　90%');
  shapes.push(`<path d="M226 256H287V273" stroke="${wire}" stroke-width="1.45" fill="none"/>`);
  text(287, 286, '遮住 1408 格', 13);
  text(287, 306, '只傳索引', 13);
  arrow('M287 319V347');
  for (const [y, h, fill] of [[297,48,mint], [476,46,lilac]]) {
    rect(14, y-6, 218, h, fill);
    rect(11, y-3, 218, h, fill);
  }
  box('encoder', 8, 297, 218, 48, mint, 'Encoder × 12', '160 × 768');
  box('bridge', 8, 361, 218, 35, mint, 'LN 與投影　160 × 384');
  box('', 237, 349, 100, 44, sand, 'Mask token', '× 1408');
  arrow('M287 393V435H228');
  box('join', 8, 416, 218, 39, lilac, '加位置再拼接　1568 × 384');
  box('decoder', 8, 476, 218, 46, lilac, 'Decoder × 4', '1568 × 384');
  box('head', 8, 540, 218, 44, lilac, '只重建遮住的位置', '1408 × 1536');
  text(287, 498, '取原始像素', 13);
  text(287, 516, '當作答案', 13);
  box('target', 238, 540, 98, 44, sand, '像素目標', '1408 × 1536');
  arrow('M287 584V593H193V600');
  box('loss', 8, 602, 218, 40, paper, 'MSE　遮罩區的均方誤差');
  box('transfer', 238, 602, 114, 40, paper, '另見動作分類');
  return svg('VideoMAE 預訓練架構',
    '圖中省略批次軸。左側從 16 幀影片中編碼 160 個可見區塊，右側保留遮罩索引。解碼器預測遮住的 1408 格，再與原片的標準化像素比較。');
}

function transformer({box, text, arrow, shapes, svg}, step, layer) {
  const [part, depth, n, d, heads, tint] = step === 'encoder'
    ? ['Encoder', 12, 160, 768, 12, mint]
    : ['Decoder', 4, 1568, 384, 6, lilac];
  const size = `${n} × ${d}`, title = `${part}　${layer} / ${depth}　·　${size}`;
  text(180, 14, title, 16);
  const rows = [
    ['ln1', blue, 'LayerNorm 1', size],
    ['qkv', tint, 'Q、K、V 投影', `各 ${size}`],
    ['split', paper, `分成 ${heads} 頭`, `每頭 ${n} × 64`],
    ['score', tint, '(Q ÷ 8) · Kᵀ', `${n} × ${n}`],
    ['softmax', sand, 'Softmax', '逐列正規化'],
    ['mix', tint, '權重 · V', `每頭 ${n} × 64`],
    ['merge', paper, '合併所有頭', size],
    ['out', tint, '輸出投影', size],
    ['add1', sand, '殘差相加', 'Y = X + Attention'],
    ['ln2', blue, 'LayerNorm 2', size],
    ['fc1', tint, 'Linear 1', `${n} × ${4*d}`],
    ['gelu', sand, 'GELU', '逐元素運算'],
    ['fc2', tint, 'Linear 2', size],
    ['add2', sand, '殘差相加', 'Y + MLP 輸出']
  ];
  // Group only attention/MLP operations. Both residuals start before LayerNorm.
  for (const [name, y, height] of [['Multi-Head Attention', 83, 294], ['MLP', 461, 126]]) {
    shapes.push(`<rect x="5" y="${y}" width="311" height="${height}" rx="4" fill="#f7fafc"
      stroke="#78909f" stroke-dasharray="4 3"/><g transform="translate(17 ${y + height/2}) rotate(-90)">`);
    text(0, 0, name, 13);
    shapes.push('</g>');
  }
  arrow('M169 33V45');
  for (const [y1, y2, label] of [[33,398,'X'], [419,608,'Y']]) {
    arrow(`M169 ${y1}H342V${y2}H310`);
    shapes.push(`<circle cx="169" cy="${y1}" r="3" fill="${wire}"/>`);
    const cy = (y1 + y2) / 2;
    shapes.push(`<circle cx="342" cy="${cy}" r="12" fill="#fff" stroke="${wire}"/>`);
    text(342, cy, label, 15);
  }
  rows.forEach(([key, fill, label, value], i) => {
    const y = 47 + 42*i;
    if (i) arrow(`M169 ${y-12}V${y-2}`);
    box(key, 30, y, 278, 30, fill, label, value);
  });
  arrow('M169 623V644');
  return svg(title, `輸入 X 經過正規化與 ${heads} 頭自注意力，再加回 X 得到 Y。第二次正規化接兩層線性變換，中間經過 GELU，最後加回 Y。`);
}

export function diagram(step, op, layer = 1, showOverview = false) {
  if (!showOverview && (step === 'encoder' || step === 'decoder')) {
    return transformer(drawing(step, op || 'ln1'), step, layer);
  }
  return overview(drawing(step));
}

export function classification() {
  const {text, box, arrow, svg} = drawing();
  text(95, 17, '預訓練 · 重建像素', 17);
  text(365, 17, '微調後 · 辨識動作', 17);
  for (const x of [95, 365]) {
    for (const y of [83, 155, 227]) arrow(`M${x} ${y}v22`);
  }
  box('', 5, 35, 180, 48, blue, '遮掉約九成', '160 × 768');
  box('', 275, 35, 180, 48, blue, '不遮罩', '1568 × 768');
  box('', 5, 107, 180, 48, mint, 'Encoder × 12', '160 × 768');
  box('', 275, 107, 180, 48, mint, 'Encoder × 12', '1568 × 768');
  text(230, 118, '沿用權重', 15);
  arrow('M185 137H273', true);
  box('', 5, 179, 180, 48, lilac, '降維、補上遮罩', 'Decoder × 4');
  box('', 5, 251, 180, 48, sand, '重建遮罩區', '1408 × 1536');
  box('', 275, 179, 180, 48, lilac, '平均池化 → LayerNorm', '768 維');
  box('', 275, 251, 180, 48, sand, 'Linear 分類頭', 'Kinetics-400 · 400 類');
  return svg('從 VideoMAE 預訓練遷移到動作分類',
    '動作分類沿用編碼器權重，移除解碼器。把全部 1568 個位置的特徵取平均，經 LayerNorm 後送入分類頭。', '460 304');
}
