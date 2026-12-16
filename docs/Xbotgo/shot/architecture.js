// All coordinates are in the same 360 × 620 paper frame, including detail views.
const ink = '#142e46', edge = '#46647a', active = '#b74b16';
const white = '#fff', blue = '#e5f0fc', mint = '#ddf3ed';
const streams = [
  ['ball', '球', 48, 'YOLO26s + YOLO11s'],
  ['scene', '場景', 768, 'ConvNeXt-Tiny'],
  ['action', '動作', 512, 'R3D-18'],
  ['motion', '運動', 51, 'Motion'],
  ['audio', '聲音', 48, 'Audio']
];
const dilation = [1, 2, 4, 8, 16, 1];
let serial = 0;

function drawing(step, operation, overview) {
  const uid = 'shot-architecture-' + ++serial;
  const marks = [];
  function text(x, y, label, size = 15, weight = 600) {
    marks.push(`<text x="${x}" y="${y}" dy=".34em" font-size="${size}" font-weight="${weight}">${label}</text>`);
  }
  function group(x, y, width, height) {
    marks.push(`<rect x="${x}" y="${y}" width="${width}" height="${height}"
      rx="4" stroke="${edge}" stroke-dasharray="5 4" fill="#f6f9fc"/>`);
  }
  function arrow(d) {
    marks.push(`<path d="${d}" stroke="${edge}" stroke-width="1.45" fill="none"
      stroke-linejoin="round" marker-end="url(#${uid}-tip)"/>`);
  }
  function candidate(d) {
    marks.push(`<path d="${d}" stroke="${edge}" stroke-width="1.5" stroke-dasharray="4 3" fill="none"/>`);
  }
  function down(x, from, to) {
    arrow(`M${x} ${from}V${to-2}`);
  }
  // A layer in the overview remembers the selected operation inside that layer.
  function box(key, x, y, w, h, name, detail = '', fill = white) {
    const [id, first] = key.split('.');
    const op = overview && step === id ? operation : first;
    const selected = step === id && op === operation;
    const cx = x+w/2, cy = y+h/2;
    const label = [name, detail].filter(Boolean).join('，');
    marks.push(`<a href="#${id}" data-step="${id}" data-op="${op}" aria-label="${label}"${selected?' aria-current="step"':''}>
      <rect x="${x}" y="${y}" width="${w}" height="${h}" rx="3" fill="${selected?'#ffedd2':fill}"
        stroke="${selected?active:edge}" stroke-width="${selected?3:1.2}"/>`);
    if (selected) marks.push(`<path d="M${x+3} ${cy-5}l6 5-6 5Z" fill="${active}"/>`);
    text(cx, cy-(detail ? 9 : 0), name, w < 115 ? 14 : 15);
    if (detail) text(cx, cy+9, detail, w < 80 ? 13 : 14, 500);
    marks.push('</a>');
  }
  function svg(title, description) {
    return `<svg xmlns="http://www.w3.org/2000/svg" id="${uid}" viewBox="0 0 360 620" width="100%"
       role="group" aria-labelledby="${uid}-title" aria-describedby="${uid}-desc" text-anchor="middle" fill="${ink}">
      <title id="${uid}-title">${title}</title>
      <desc id="${uid}-desc">${description}</desc>
      <defs><marker id="${uid}-tip" viewBox="0 0 8 8" refX="8" refY="4" orient="auto"
        markerUnits="userSpaceOnUse" markerWidth="7" markerHeight="7"><path d="M0 0L8 4 0 8Z" fill="${edge}"/></marker></defs>
      <style>
        #${uid}{display:block;background:white;font-family:Arial,"Microsoft JhengHei","PingFang TC",sans-serif}
        #${uid} a{cursor:pointer;text-decoration:none;fill:${ink}}
        #${uid} a:not([aria-current]):hover rect{stroke:#08685f;stroke-width:2.5}
        #${uid} a:focus-visible rect{stroke-width:3;stroke-dasharray:5 3}
      </style>
      ${marks.join('')}
    </svg>`;
  }
  return {box, group, text, arrow, candidate, down, svg};
}

function overall({box, group, text, arrow, candidate, down, svg}) {
  box('story.intro', 5, 4, 99, 42, '比賽影片');
  arrow('M104 25H126');
  box('model.intro', 128, 4, 104, 42, '五路特徵', '含雙 YOLO', blue);
  box('dataset.intro', 248, 4, 107, 42, '訓練標註', '對照答案');
  group(5, 60, 107, 52);
  text(58.5, 77, 'RF-DETR', 14);
  text(58.5, 95, '複查候選', 13, 500);
  candidate('M112 78H119V37H128');
  down(180, 46, 60);
  box('input.align', 128, 60, 227, 52, '對齊與標準化', '1 × 96 × 1427', blue);
  down(180, 112, 126);
  box('split.transpose', 5, 126, 350, 36, '轉置後拆成五路　1 × 1427 × 96');
  streams.forEach(([id, name, c], i) => {
    const x = 6 + i*71;
    down(x+32, 162, 180);
    box(id+'.conv', x, 180, 64, 60, name, c+' → 32', blue);
    down(x+32, 240, 258);
  });
  box('merge.cat', 5, 258, 350, 36, 'Concat　1 × 160 × 96', '', mint);
  down(180, 294, 309);
  box('fusion.conv', 5, 309, 350, 36, '1 × 1 融合　1 × 128 × 96', '', blue);

  group(4, 360, 352, 129);
  down(60, 345, 368);
  dilation.forEach((d, i) => {
    const x = 12 + 120*(i < 3 ? i : 5-i);
    box('r'+(i+1)+'.bn1', x, i < 3 ? 368 : 438, 96, 43, 'R'+(i+1), 'd = '+d, mint);
  });
  arrow('M108 389H130');
  arrow('M228 389H250');
  down(300, 411, 438);
  arrow('M252 459H230');
  arrow('M132 459H110');
  text(180, 424, 'TCN　六個殘差區塊', 14);
  down(60, 481, 505);
  box('head.bn', 5, 505, 350, 46, 'BN → SiLU → Conv1d → 轉置', '1 × 96 × 5', blue);
  down(115, 551, 568);
  box('scores.sigmoid', 5, 568, 220, 47, 'Sigmoid 與找峰值', '補上時間偏移', mint);
  arrow('M225 591H246');
  box('summary.intro', 248, 568, 107, 47, '事件結果');
  return svg('Shot 模型總圖',
    '五路特徵各投影成 32 個通道，合併後經過六個殘差區塊。每個時間點輸出五個值，再解出事件時間。');
}

// The input and output sit outside the dashed frame for each subnetwork.
function stack({box, group, text, arrow, down, svg}, title, rows, skip = false) {
  const width = skip ? 274 : 322;
  const height = Math.min(68, Math.floor(565/rows.length)-16);
  const stride = (561-height)/(rows.length-1);
  const y = i => 45 + Math.round(stride*i);
  text(180, 18, title, 17);
  group(9, y(1)-8, width+20, y(rows.length-2)+height-y(1)+16);
  if (skip) {
    arrow(`M${19+width} ${45+height/2}H336V${606-height/2}H${21+width}`);
    text(320, 239, 'X', 16);
    text(320, 264, '旁', 14);
    text(320, 283, '路', 14);
  }
  rows.forEach(([key, name, detail, fill], i) => {
    if (i) down(19+width/2, y(i-1)+height, y(i));
    box(key, 19, y(i), width, height, name, detail, fill);
  });
  return svg(title, rows.map(row => row[1]).join(' → '));
}

function input(fig) {
  return stack(fig, '同一段影片，逐欄標準化', [
    ['model.intro', '五路特徵', '每個時間點共 1427 個值'],
    ['input.align', '對齊時間軸　4 Hz × 24 秒', '1 × 96 × 1427', blue],
    ['input.center', '減掉這段影片的平均值 μ', 'μ　1 × 1427 → 1 × 1 × 1427', mint],
    ['input.scale', '除以 max(σ, 0.0001)', 'σ　1 × 1427 → 1 × 1 × 1427', mint],
    ['input.clip', '限制在 [−6, 6]', '1 × 96 × 1427', mint],
    ['split.transpose', '轉置　時間軸放到最後', '1 × 1427 × 96']
  ]);
}

function branches({box, group, text, arrow, down, svg}) {
  text(180, 18, '沿通道切成五路', 17);
  box('input.clip', 19, 45, 322, 50, '標準化後的輸入', '1 × 96 × 1427');
  down(180, 95, 119);
  box('split.transpose', 19, 119, 322, 54, '轉置　[批次, 通道, 時間]', '1 × 1427 × 96', blue);
  group(28, 198, 304, 323);
  text(96, 219, '通道編號', 14);
  text(264, 219, '投影', 14);
  let start = 0;
  streams.forEach(([id, name, c], i) => {
    const y = 238+i*57;
    arrow(`M42 173V185H12V${y+23}H39`);
    box('split.'+id, 41, y, 110, 46, name, start+'–'+(start+c-1));
    arrow(`M151 ${y+23}H207`);
    box(id+'.conv', 209, y, 110, 46, c+' → 32', '1 × 32 × 96', blue);
    arrow(`M319 ${y+23}H348V540H319V559`);
    start += c;
  });
  box('merge.cat', 19, 561, 322, 48, '沿通道拼接', '1 × 160 × 96', mint);
  return svg('拆分與投影', '通道從 0 開始編號。五路各取連續一段，各自投影成 32 個通道。');
}

function projection(fig, [id, name, c, source]) {
  if (id === 'ball') {
    fig.group(22, 125, 138, 26);
    fig.text(91, 138, 'RF-DETR 複查候選', 13);
    fig.candidate('M91 125V113');
  }
  return stack(fig, name+'特徵的投影', [
    ['split.'+id, source, '1 × '+c+' × 96'],
    [id+'.conv', 'Conv1d　卷積核寬 1', c+' → 32　｜　1 × 32 × 96', blue],
    [id+'.bn', 'BatchNorm1d', '使用已保存的平均值與變異數', mint],
    [id+'.silu', 'SiLU　x ⊙ σ(x)', 'Dropout1d 在推論時原樣通過', mint],
    ['merge.cat', '與其他四路拼接', '1 × 160 × 96']
  ]);
}

function fusion({box, text, down, group, svg}) {
  text(180, 18, '五路合併，再混合通道', 17);
  box('split.transpose', 5, 47, 350, 55, '依通道拆成五路', '1 × 1427 × 96');
  group(3, 134, 354, 107);
  streams.forEach(([id, name], i) => {
    const x = 6+i*71;
    down(x+32, 102, 146);
    box(id+'.silu', x, 146, 64, 82, name, '32 維', blue);
    down(x+32, 228, 274);
  });
  box('merge.cat', 5, 274, 350, 72, 'Concat　5 × 32 = 160', '1 × 160 × 96', mint);
  down(180, 346, 400);
  box('fusion.conv', 5, 400, 350, 72, 'Conv1d　卷積核寬 1', '160 → 128　｜　1 × 128 × 96', blue);
  down(180, 472, 526);
  box('r1.bn1', 5, 526, 350, 72, '進入第一個 TCN 殘差區塊', '1 × 128 × 96');
  return svg('拼接與融合', '五路各 32 個通道，依照原有順序拼接，再由卷積將 160 個通道轉成 128 個。');
}

function residual(fig, id) {
  const n = Number(id.slice(1)), d = dilation[n-1];
  const prev = n === 1 ? 'fusion.conv' : 'r'+(n-1)+'.add';
  return stack(fig, 'TCN 殘差區塊 R'+n, [
    [prev, '輸入 X', '1 × 128 × 96'],
    [id+'.bn1', 'BatchNorm1d ①', '', mint],
    [id+'.act1', 'SiLU ①', '', mint],
    [id+'.window', 'd = '+d+'　左右各補 '+d+' 個 0', '取出 i − '+d+'、i、i + '+d, blue],
    [id+'.conv3', 'Conv1d　卷積核寬 3', '1 × 128 × 96', blue],
    [id+'.bn2', 'BatchNorm1d ②', '', mint],
    [id+'.act2', 'SiLU ②', 'Dropout 在推論時原樣通過', mint],
    [id+'.conv1', 'Conv1d　卷積核寬 1', 'F(X)　1 × 128 × 96', blue],
    [id+'.add', '逐格相加　X + F(X)', '1 × 128 × 96']
  ], true);
}

function head(fig) {
  return stack(fig, '輸出層　每個時刻給五個值', [
    ['r6.add', '第六個殘差區塊的輸出', '1 × 128 × 96'],
    ['head.bn', 'BatchNorm1d', '1 × 128 × 96', mint],
    ['head.silu', 'SiLU　x ⊙ σ(x)', '1 × 128 × 96', mint],
    ['head.conv', 'Conv1d　128 → 5', '1 × 5 × 96', blue],
    ['head.bias', '加上五個偏置', '1 × 5 × 96', blue],
    ['head.transpose', '轉置　[批次, 時間, 輸出]', '1 × 96 × 5', mint],
    ['scores.sigmoid', 'Sigmoid　只處理四個分類值', '時間偏移保留秒數']
  ]);
}

function scores(fig) {
  return stack(fig, '從分數找出事件時間', [
    ['head.transpose', '輸出層　1 × 96 × 5', '射門、時間偏移、回傳、撲救、角球'],
    ['scores.sigmoid', 'Sigmoid　只處理四個分類值', '時間偏移保留秒數', blue],
    ['scores.peaks', '找出射門曲線的局部峰值 i', '教學預設　門檻 0.5，間隔 2 秒', mint],
    ['scores.time', 'i / 4 + clip(Δ, −0.75, 0.75)', '再限制在 0 至 23.75 秒', mint],
    ['summary.intro', '回到比賽影片', '對照事件發生的時間']
  ]);
}

export function diagram(id, op, overview = false) {
  const fig = drawing(id, op, overview);
  if (overview) return overall(fig);
  if (id === 'input') return input(fig);
  if (id === 'split') return branches(fig);
  const stream = streams.find(s => s[0] === id);
  if (stream) return projection(fig, stream);
  if (id === 'merge' || id === 'fusion') return fusion(fig);
  if (/^r[1-6]$/.test(id)) return residual(fig, id);
  if (id === 'head') return head(fig);
  if (id === 'scores') return scores(fig);
  return overall(fig);
}
