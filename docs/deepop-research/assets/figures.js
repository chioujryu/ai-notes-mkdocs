export const titles = {
  overview: '圖 1　從原片到互動故事',
  vision: '圖 2　影片編碼與圖文交錯',
  delta: '圖 3　Gated DeltaNet',
  attention: '圖 4　注意力與前饋網路',
  temporal: '圖 5　時序編碼與剪輯預測',
  paths: '圖 6　選擇與合流'
};

const ink = '#132e45', wire = '#47647a', teal = '#0a665f';
const blue = '#e6f1fb', green = '#dff3ec', white = '#fff', paper = '#f4f8fa';

function text(x, y, value, size = 14, weight = 600, fill = ink) {
  return `<text x="${x}" y="${y}" dy=".34em" font-size="${size}" font-weight="${weight}" fill="${fill}">${value}</text>`;
}

function panel(x, y, w, h, fill, stroke = wire, extra = '') {
  return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="3" stroke="${stroke}" fill="${fill}" ${extra}/>`;
}

function box(cx, y, w, h, fill, title, detail) {
  return panel(cx-w/2, y, w, h, fill) +
    text(cx, y+h/2-(detail ? 9 : 0), title) + (detail ? text(cx, y+h/2+9, detail, 13, 500) : '');
}

function operator(x, y, value) {
  return `<circle cx="${x}" cy="${y}" r="10" fill="white" stroke="${ink}" stroke-width="1.3"/>` +
    text(x, y, value, 16);
}

// Each link covers a complete operation. In the overview a collapsed group
// links back to the current substep, so zooming out never loses the reader.
function canvas(name, key) {
  const id = 'dp-' + name + '-' + key;
  const arrow = (d, dashed = false) =>
    `<path d="${d}" stroke="${wire}" stroke-width="1.4" fill="none" stroke-linejoin="round"
      ${dashed ? 'stroke-dasharray="4 3"' : ''} marker-end="url(#${id}-tip)"/>`;
  const down = (x, from, to) => arrow(`M${x} ${from}V${to-1}`);
  function block(keys, cx, y, w, h, fill, title, detail = '', inside = '') {
    const options = keys.split(' ');
    const active = options.includes(key);
    const target = active ? key : options[0];
    const labelY = inside ? y+15 : y+h/2-(detail ? 9 : 0);
    return `<a href="#${target}" data-target="${target}" aria-label="${title}" ${active ? 'aria-current="step"' : ''}>
      ${panel(cx-w/2, y, w, h, fill, wire, 'class="dp-frame"')}
      ${text(cx, labelY, title)}
      ${detail ? text(cx, labelY+18, detail, 13, 500) : ''}
      ${inside}
      ${active ? `<path d="M${cx-w/2+5} ${labelY-5}l6 5-6 5Z" fill="#9f4100"/>` : ''}
    </a>`;
  }
  function svg(desc, contents) {
    return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 340 492" width="100%" id="${id}"
      text-anchor="middle" role="group" aria-labelledby="${id}-title" aria-describedby="${id}-desc">
      <title id="${id}-title">${titles[name]}</title>
      <desc id="${id}-desc">${desc}</desc>
      <defs><marker id="${id}-tip" viewBox="0 0 7 7" refX="6.9" refY="3.5"
        markerWidth="7" markerHeight="7" markerUnits="userSpaceOnUse" orient="auto">
        <path d="M0 0L7 3.5 0 7Z" fill="${wire}"/></marker></defs>
      <style>
        #${id} { display:block; font-family:Arial,"Microsoft JhengHei","PingFang TC",sans-serif }
        #${id} a { cursor:pointer; text-decoration:none }
        #${id} .dp-frame { stroke-width:1.2 }
        #${id} a[aria-current] .dp-frame { fill:#ffebcb; stroke:#b34b05; stroke-width:2.7 }
        #${id} a:hover .dp-frame { stroke:#09695e; stroke-width:2.4 }
        #${id} a:focus-visible .dp-frame { stroke:#132e45; stroke-width:3; stroke-dasharray:5 3 }
      </style>
      ${contents}
    </svg>`;
  }
  return { arrow, down, block, svg };
}

function overview({ arrow, down, block, svg }) {
  return svg('原片分成影像與逐字稿，4B 找證據，9B 依已核對的事件編排故事。虛線是選用的剪輯預測提案。',
    block('story problem timeline', 170, 5, 316, 30, green, '原片 08:40　·　對齊時間與證據') +
    arrow('M170 35v6H89v7') + arrow('M170 41H251v7') +
    block('pixels patch vit merge', 89, 49, 154, 48, blue, '影片編碼器', 'ViT × 24 ＋ 合併') +
    box(251, 49, 154, 48, green, '語音與文字', '逐字稿 ＋ 片段 ID') +
    down(89, 97, 111) + down(251, 97, 111) +
    block('fusion', 170, 111, 316, 28, blue, '視覺與文字 token 交錯排列') +
    down(170, 139, 151) +
    panel(12, 151, 316, 107, paper, wire, 'stroke-dasharray="5 3"') +
    text(170, 167, 'Qwen3.5-4B　·　4 層 × 8 組') +
    block('delta memory', 121, 181, 196, 28, blue, '3 × Gated DeltaNet') +
    down(121, 209, 221) +
    block('gated', 121, 221, 196, 27, blue, '1 × Gated Attention') +
    block('ffn', 273, 181, 88, 67, green, '每層含', 'SwiGLU') +
    down(89, 258, 271) + arrow('M251 258v12', true) +
    block('evidence', 89, 271, 154, 47, blue, 'LM Head', '事件與證據') +
    block('feature encoder boundary role compatibility', 251, 271, 154, 47, green, '剪輯預測提案', '時序 ＋ 三個頭') +
    down(89, 318, 332) + arrow('M251 318v13', true) +
    block('planner', 170, 332, 316, 43, blue, 'Qwen3.5-9B', '讀取事件表、關鍵幀與時長限制') +
    down(170, 375, 388) +
    block('choice', 170, 388, 316, 29, blue, '挑選片段 ID　·　撰寫選項') +
    down(170, 417, 430) +
    block('search validation', 170, 429, 316, 24, green, '檢查每條路徑　·　輸出剪輯表') +
    down(170, 453, 465) +
    block('metrics data refs', 170, 465, 316, 24, white, '觀眾回饋與評估'));
}

function vision({ arrow, down, block, svg }, branch, planner) {
  const strips = Array.from({length: 3}, (_, n) => {
    const x = 31+n*100;
    return panel(x, 32, 78, 36, white) +
      [0, 1, 2, 3].map(i => panel(x+5+i*18, 36, 14, 4, wire)).join('') +
      text(x+39, 54, (planner?['E04','＋','E05']:['194 s', '196 s', '198 s'])[n], 13);
  }).join('');
  const slots = ['時間', '圖', '圖', '…', '圖', '字幕', '指令'].map((t, i) =>
    panel(25+i*42, 450, 38, 27, t==='圖' ? '#b9dfef' : white) + text(44+i*42, 464, t, 13)).join('');
  return svg('每對幀在自己的視覺區段內做注意力。四個相鄰塊合併為一個視覺 token，再與文字交錯。',
    block('pixels', 170, 5, 316, 72, green, (planner?'2 張關鍵幀':'30 幀影片')+'　·　320 × 576', '', strips) +
    down(170, 77, 91) +
    block('patch', 170, 91, 316, 46, blue, 'Conv3D　·　2 × 16 × 16', planner?'1,440 × 1,536 → 1,440 × 1,152':'10,800 × 1,536 → 10,800 × 1,024') +
    down(170, 137, 149) + operator(170, 159, '+') +
    arrow('M263 159H181') + text(289, 159, '位置', 13) +
    down(170, 169, 180) +
    block('vit', 170, 180, 316, 159, paper, 'Vision Transformer × '+(planner?27:24), '',
      box(170, 211, 222, 26, blue, 'LayerNorm → 雙向注意力') +
      arrow('M170 206H36V257H159') + down(170, 237, 247) + operator(170, 257, '+') +
      text(92, 247, '殘差', 13, 500) +
      down(170, 267, 280) + box(170, 280, 222, 26, blue, 'LayerNorm → MLP') +
      arrow('M170 272H303V323H181') + down(170, 306, 313) + operator(170, 323, '+') +
      text(246, 314, '殘差', 13, 500)) +
    down(170, 339, 353) +
    block('merge', 170, 353, 316, 49, blue, 'LayerNorm → 2 × 2 拼接 → MLP', planner?'360 × 4,608 → 360 × 4,096':'2,700 × 4,096 → 2,700 × 2,560') +
    down(170, 402, 416) +
    block('fusion', 170, 416, 316, 71, green, planner?'替換圖片占位符　·　L × 4,096':'替換影片占位符　·　L × 2,560', '', slots));
}

function delta({ arrow, down, block, svg }, branch, planner) {
  return svg('因果卷積整理最近四個位置。每個值頭用保留率衰減舊狀態，再按寫入率修正預測的誤差，最後用查詢向量讀出內容並套用輸出閘。',
    box(161, 4, 270, 27, white, '輸入 X　·　L × '+(planner?'4,096':'2,560')) +
    arrow('M296 17H332V474H172') + down(161, 31, 44) +
    block('delta', 161, 44, 305, 158, paper, 'RMSNorm → 線性投影', '',
      arrow('M161 69H89V81') + arrow('M161 69H240V81') +
      box(89, 82, 139, 28, blue, 'Q、K、V') +
      box(240, 82, 139, 28, green, 'a、b、z') +
      down(89, 110, 123) + down(240, 110, 123) +
      box(89, 123, 139, 67, blue, '因果卷積（核寬 4）', 'SiLU → Q/K 正規化') +
      box(240, 123, 139, 67, green, 'α、β、SiLU(z)', '保留、寫入、輸出')) +
    down(89, 202, 216) + down(240, 202, 216) +
    block('memory', 161, 216, 305, 191, paper, '遞迴記憶　·　每頭 128 × 128', '',
      box(161, 244, 226, 27, green, '衰減　D = α Sₜ₋₁') +
      down(161, 271, 284) +
      box(161, 284, 226, 27, blue, '算誤差　δ = β (v − kD)') +
      down(161, 311, 324) +
      box(161, 324, 226, 27, green, '寫入　Sₜ = D + kᵀδ') +
      arrow('M274 337H299V257H275', true) +
      down(161, 351, 364) +
      box(161, 364, 226, 29, blue, '讀出　o = q Sₜ / √128')) +
    down(161, 407, 421) +
    box(161, 421, 305, 29, blue, 'RMSNorm(o) ⊙ SiLU(z) → 投影') +
    down(161, 450, 464) + operator(161, 474, '+') + text(87, 474, '加回 X', 13));
}

function attention({ arrow, down, block, svg }, branch, planner, layer) {
  const linear=layer%4!==0;
  return svg('這層使用'+(linear?'遞迴記憶':'完整注意力')+'。加回殘差後進入有兩路投影的 SwiGLU，最後再次加回殘差。',
    box(170, 4, 284, 26, white, 'X　·　語言解碼器第 '+layer+' 層') +
    arrow('M312 17H335V295H181') + down(170, 30, 43) +
    (linear ? block('delta',163,43,310,93,blue,'Gated DeltaNet','RMSNorm → 投影 → 因果卷積') +
      down(163,136,151) +
      block('memory',163,151,310,124,green,'衰減、寫入與讀出','正規化 → 輸出閘 → 投影') :
    block('gated', 163, 43, 310, 232, paper, 'RMSNorm → 分頭投影', '',
      arrow('M163 68H115v12') + arrow('M163 68H262v12') +
      box(115, 81, 190, 44, blue, '16 Q 頭、4 KV 頭', 'Q/K 正規化 ＋ M-RoPE') +
      box(262, 81, 86, 44, green, 'Gate', 'σ(g)') +
      down(115, 125, 139) +
      box(115, 139, 190, 47, blue, 'QKᵀ / 16 ＋ 因果遮罩', 'P = Softmax(分數)') +
      down(115, 186, 199) + box(115, 199, 116, 25, blue, 'P · V') +
      arrow('M173 211H251') + down(262, 125, 201) + operator(262, 211, '⊙') +
      down(262, 221, 236) + box(163, 236, 260, 27, blue, '合併各頭 → 輸出投影'))) +
    down(170, 275, 285) + operator(170, 295, '+') +
    text(95, 295, '殘差 U', 13) +
    arrow('M170 305v7H335V474H181') + down(170, 305, 323) +
    block('ffn', 163, 323, 310, 131, paper, 'RMSNorm → SwiGLU', '',
      arrow('M163 348H90v7') + arrow('M163 348H236v7') +
      box(90, 356, 131, 27, green, 'SiLU(X′ · Wg)') +
      box(236, 356, 131, 27, blue, 'X′ · Wu') +
      arrow('M90 383v17H152') + arrow('M236 383v17H174') + operator(163, 400, '⊙') +
      down(163, 410, 420) + box(163, 420, 204, 24, blue, '降維投影 Wd')) +
    down(170, 454, 464) + operator(170, 474, '+') + text(95, 474, '加回 U', 13));
}

function temporal({ arrow, down, block, svg }) {
  const events = Array.from({length:7}, (_, i) => box(38+i*44, 5, 39, 28, white, 'E0'+(i+1))).join('');
  return svg('研究提案讀出七個片段的最後一個有效輸入向量，加上時間資訊後做雙向注意力。三個預測頭同時讀取上下文向量。切點與角色交給編輯核對，接續機率用於搜尋路徑。',
    events + down(170, 33, 47) +
    block('feature', 170, 47, 316, 127, paper, '凍結 Qwen3.5-4B', '',
      box(92, 76, 143, 36, blue, '末位置向量 H', '7 × 2,560') +
      box(248, 76, 143, 36, white, '原片秒數 T', '7 × 3') +
      down(92, 112, 123) + down(248, 112, 123) +
      box(92, 123, 143, 40, green, '線性投影', '2,560 → 512') +
      box(248, 123, 143, 40, green, '時間嵌入', '起點、終點、時長')) +
    arrow('M92 174v17H159') + arrow('M248 174v17H181') + operator(170, 191, '+') +
    down(170, 201, 215) +
    block('encoder', 170, 215, 316, 58, green, '雙向 Transformer × 2', '8 頭 × 64 維　·　Z 為 7 × 512') +
    arrow('M170 273v15H60v15') + arrow('M170 288H280v15') + down(170, 273, 304) +
    block('boundary', 60, 304, 102, 65, green, '切點與分數', '7 × 3') +
    block('role', 170, 304, 102, 65, green, '敘事角色', '7 × 7') +
    block('compatibility', 280, 304, 102, 65, green, '有向配對', '7 × 7') +
    down(60, 369, 388) + down(170, 369, 388) + down(280, 369, 388) +
    box(115, 388, 211, 42, white, '交給編輯核對') +
    block('search', 280, 388, 102, 42, paper, '遮罩與搜尋') +
    down(280, 430, 445) + box(170, 445, 316, 40, blue, '沿用原片切點　·　兩條 40 秒路徑'));
}

function paths({ arrow, down, block, svg }, branch) {
  const a = branch === 'A';
  const selected = a ? '路徑 A 經過 E05' : '路徑 B 經過 E04';
  return svg(selected + '。兩條路都在 14 秒做選擇，22 秒合流，片長 40 秒。等待選擇的時間另計。',
    text(170, 13, '原片　08:40', 14) +
    Array.from({length:7}, (_, i) => box(38+i*44, 32, 39, 30, (a ? i===4 : i===3) ? green : white, 'E0'+(i+1))).join('') +
    down(170, 62, 79) +
    block('search', 170, 79, 316, 63, blue, '搜尋合法片段　·　' + selected, '開場 E01 ＋ E02 ＋ E03') +
    down(170, 142, 157) +
    box(170, 157, 202, 30, paper, '00:14　觀眾選擇') +
    arrow('M170 187v12H89v12') + arrow('M170 199H251v12') +
    box(89, 212, 154, 63, a ? green : white, 'A　翻名牌', 'E05　·　8 秒') +
    box(251, 212, 154, 63, a ? white : green, 'B　聽評語', 'E04　·　8 秒') +
    text(89, 292, '已經知道店名', 13, a ? 700 : 500, a ? teal : ink) +
    text(251, 292, '還不知道店名', 13, a ? 500 : 700, a ? ink : teal) +
    arrow('M89 275v5H23v34H170v11') + arrow('M251 275v5H317v34H214v11') +
    block('validation', 170, 326, 316, 66, blue, '00:22　合流前檢查資訊差', 'E06 必須讓兩路觀眾都聽懂揭曉') +
    down(170, 392, 407) + box(170, 407, 316, 40, green, 'E06 揭曉 12 秒 ＋ E07 收尾 6 秒') +
    down(170, 447, 460) + text(170, 475, '00:40　結束　·　14 ＋ 8 ＋ 18 秒'));
}

const figures = { overview, vision, delta, attention, temporal, paths };
export function figure(name, key, branch = 'A', planner = false, layer = 4) {
  return figures[name](canvas(name, key), branch, planner, layer);
}
