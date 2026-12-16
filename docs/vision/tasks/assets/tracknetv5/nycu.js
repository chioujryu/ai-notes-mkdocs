// 五幀示範。以列存放像素，欄存放通道。所有權重固定，與球的位置無關。
import {seq, grid, tr, sum, dot, map, add, mul, scale, cat, mm, sigmoid, silu, recorder}
  from '../../../../javascripts/lesson-math.js';

const smooth = [[0, .05, 0], [.05, .8, .05], [0, .05, 0]];
const row = x => [x.flat()];
const scalar = x => [[x]];
const square = a => {
  const n = Math.sqrt(a.length);
  return grid(n, n, (i, j) => a[n * i + j]);
};
const pack = planes => tr(planes.map(p => p.flat()));
const unpack = x => tr(x).map(square);
const series = (name, planes) => planes.map((m, i) => [name + (i + 1), m]);
const plane = '1×1×288×512';
const full = (c, factor) => `1×${c}×${288 / factor}×${512 / factor}`;
const product = (a, w, output, x, result = mm(x,w)) => [[a, x], '·', ['W', w], '=', [output, result]];

// PyTorch Conv2d uses unflipped kernels. A row of patches holds one 3×3 neighbourhood.
function patches(x) {
  return x.flatMap((r,i) => r.map((_,j) =>
    seq(9, k => x[i + Math.floor(k / 3) - 1]?.[j + k % 3 - 1] ?? 0)));
}
function filter(x, kernel) {
  const w = kernel.flat();
  return square(patches(x).map(p => dot(p, w)));
}
function pool(x, k) {
  const h = x.length / k;
  return grid(h, h, (i, j) => Math.max(...seq(k * k, n =>
    x[k * i + Math.floor(n / k)][k * j + n % k])));
}

function prepare(book, frames, bg) {
  const log = recorder(book, 'a-input');
  const base = bg.flat();
  const shape = '1×4×288×512';
  log('背景固定在哪裡？', '1×3×288×512',
    '用整段回合的中位數背景作對照。每列一個像素，從左到右再往下，三欄依序是 R、G、B。第 28 列就是 (3, 3)，座標由 0 起算。',
    ['背景 RGB', base]);
  const rgbd = frames.map((frame, i) => {
    const rgb = frame.flat();
    const delta = map(rgb, (v, y, c) => v - base[y][c]);
    const abs = map(delta, Math.abs);
    const diff = abs.map(p => [Math.trunc(sum(p)) % 256]);
    log(`第 ${i + 1} 幀 · 哪些格子跟背景不一樣？`, '1×3×288×512 → 1×1×288×512',
      '先做 RGB 差分再取絕對值。每列加總後轉 uint8，超過 255 時取除以 256 的餘數。球最亮處是 68 + 51 + 68 = 187，固定白線是 0。',
      ['RGB', rgb], '−', ['背景', base], '=', ['差值', delta], '↵', ['絕對值', abs], '→', ['背景差', diff]);
    const x = cat(rgb, diff);
    return log(`第 ${i + 1} 幀 · 補上第四欄`, shape,
      '把背景差接在藍色後面。四欄都除以 255，讓數值落在 0 到 1。',
      ['RGBΔ', x], '÷', ['尺度', scalar(255)], '=', ['X' + (i+1), scale(x, 1/255)]);
  });
  log('把五幀排好，準備分兩路', '1×20×288×512 → 1×5×4×288×512',
    '每一列仍然代表一個位置，從左往右每四欄一幀。把 20 欄看成 5 組，各有 4 欄。動態分支和視覺分支都讀這組數字。',
    ['五組 RGBΔ', cat(...rgbd)]);
  return rgbd;
}

function motionPrompt(book, rgbd) {
  const read = recorder(book, 'a-motion');
  const gray = rgbd.map(x => square(x.map(p => sum(p) / 4)));
  read('每格算一個強度', '1×5×4×288×512 → 1×5×1×288×512',
    '照重現程式把每幀的 R、G、B、背景差加起來除以 4。把每 8 列折回一排。第 3 幀的 (3, 3) 算出 (153 + 187 + 153 + 187) ÷ (4 × 255) = 2/3。白線一直亮，光看一幀還不能斷定它是球。',
    ...series('I', gray));
  const diff = gray.slice(1).map((x,t) => {
    const d = map(x, (v,i,j) => v - gray[t][i][j]);
    return read(`從第 ${t+1} 幀到第 ${t+2} 幀`, plane,
      '兩張強度圖逐格相減。變亮或變暗都代表有變化，取絕對值讓兩種訊號都留下來。',
      ['後', x], '−', ['前', gray[t]], '=', ['差', d], '↵', ['差', d], '→', ['|差|', map(d,Math.abs)]);
  });
  const total = diff.reduce(add);
  const d = read('把四段變化平均', '1×4×1×288×512 → 1×1×288×512',
    '四張絕對差逐格相加再除以 4。在 (3, 3) 有兩次明顯變化，所以 D = (0 + 11/30 + 11/30 + 0) ÷ 4 = 11/60。',
    ...series('|差|', diff), '→', ['總和', total], '÷', ['段數', scalar(4)], '=', ['D', scale(total,.25)]);

  const log = recorder(book, 'a-gate');
  const neighbours = patches(d);
  const avg = square(neighbours.map(p => sum(p) / 9));
  log('先看周圍，避免被單點閃爍騙過去', plane,
    '以每個像素為中心，從左上到右下把 3×3 九格排成一列。邊界外補 0，每次移一格。平均池化就是每列加總再除以 9。',
    ['D', d], '→', ['九格鄰域', neighbours], '→', ['AvgPool', avg]);
  const G = [[0,1,0],[1,8,1],[0,1,0]];
  const pg = patches(avg), wg = tr(row(G));
  const conv = mm(pg, wg);
  const signal = square(conv.map(([v]) => v - .5));
  log('閘門路徑 · 算出判斷依據', '1×1×3×3 核 → ' + plane,
    '對平均圖再取九格。G 保留中心和上下左右的訊息。將核攤直做矩陣乘法，再折回方形並逐格加偏置。',
    ['G',G], '→', ['X',pg], '·', ['G 攤直',wg], '=', ['XG',conv], '↵',
    ['折回', square(conv.flat())], '+', ['b',scalar(-.5)], '=', ['G 輸出',signal]);
  const scaled = scale(signal, 1/.8);
  const g = log('溫度決定閘門有多敏感', plane,
    'τ 限在 0.25 到 4，本例取 0.8。每格先除以溫度，再算 σ(z) = 1/(1+exp(−z))。g 越大，越信任下一條路的結果。',
    ['G 輸出',signal], '÷', ['τ',scalar(.8)], '=', ['z',scaled], '↵', ['z',scaled], '→', ['g',map(scaled,sigmoid)]);
  const wt = tr(row(smooth));
  const transformed = mm(neighbours,wt);
  const t = log('轉換路徑 · 直接看原始變化', '1×1×3×3 核 → ' + plane,
    'T 用另一個 3×3 核，中心權重 0.8、四鄰各 0.05，偏置 0。輸入是剛才的 D，避免把球的輪廓抹得太淡。',
    ['T',smooth], '→', ['D 鄰域',neighbours], '·', ['T 攤直',wt], '=', ['乘積',transformed],
    '↵', ['T(D)',square(transformed.flat())]);
  const keep = map(g,v=>1-v), old = mul(keep,d), change = mul(g,t);
  const f = log('融合 · 每一格選自己的比例', plane,
    '⊙ 表示同一位置互乘。先看 1−g 留下多少原始訊號，再加回 g 分配給轉換路徑的份量。',
    ['1−g',keep],'⊙',['D',d],'=',['保留',old],'↵',['g',g],'⊙',['T(D)',t],'=',['轉換',change],'↵',
    ['保留',old],'+',['轉換',change],'=',['F',add(old,change)]);
  const z = map(f,v=>12*v-2);
  const m = log('運動提示 M · 哪裡值得再看？', plane,
    '教學參數 α = 12、β = −2。先做線性轉換，再套 sigmoid。就算 D 是 0，M 也可能大於 0。這只是線索，還不能把它當球心。',
    ['F',f],'×',['α',scalar(12)],'=',['αF',scale(f,12)],'↵',['αF',scale(f,12)],'+',['β',scalar(-2)],'=',['z',z],'↵',['z',z],'→',['M',map(z,sigmoid)]);
  const priors = [pool(m,4),pool(m,2),m];
  log('一次備好三個尺寸', 'M₁ 1×1×72×128，M₂ 1×1×144×256，M₃ ' + plane,
    '從 M 分別取不重疊的 4×4、2×2 區域最大值，第三張原樣保留。這樣粗細三層解碼器都能讀到相同球路，亮點也不會被平均掉。',
    ...series('M',priors));
  return priors;
}

// Inference BN has the same fixed parameters on every teaching channel.
const bnRule = '推論 BN 用固定 μ=0、變異數=0.99999、ε=0.00001、γ=1.05、β=0，所以 (x−μ)γ/√(變異數+ε)+β = 1.05x。';
function activate(log, title, real, x, rule = '') {
  const h = scale(x, 1.05);
  return log(title + ' · BN 與 SiLU', real, rule + bnRule + '再逐格做 SiLU(z) = z × σ(z)。',
    ['x',x],'×',['倍率',scalar(1.05)],'=',['z',h],'↵',['z',h],'⊙',['σ(z)',map(h,sigmoid)],'=',['SiLU',map(h,silu)]);
}

function spacetime(book, x) {
  const log = recorder(book,'a-r21');
  const shape = '1×4×5×288×512';
  const color = [[.1],[-.2],[.1],[1]];
  const kernel = mm(color, row(smooth));
  log('把時間軸換到通道後面', '1×5×4×288×512 → ' + shape,
    '從五組 RGBΔ 各抽出同一通道，就有五幀的時間軸。正式空間核是 4×4×1×3×3。手算留一個輸出通道，用四個係數乘同一張 3×3 核，讓背景差的權重最大。每列對應一個輸入通道。',
    ['顏色',color],'·',['空間核',row(smooth)],'=',['四張核',kernel]);
  const spatial = x.map((frame,t) => {
    const mono = mm(frame,color);
    const p = patches(square(mono.flat()));
    const w = tr(row(smooth));
    const out = mm(p,w);
    log(`第 ${t+1} 幀 · 1×3×3 空間卷積`, shape,
      '這組核的乘法可以拆開算。先沿通道加權，再將結果折成方形。取九格、外圍補 0，每個位置做一次內積。感受野只有當下這一幀。',
      ...product('RGBΔ',color,'單欄',frame,mono),'↵',['九格',p],'·',['核',w],'=',['空間特徵',out]);
    return out.flat();
  });
  const a = activate(log,'空間卷積後',shape,tr(spatial),'把五幀併排，每欄一幀。');
  const taps = grid(5,5,(i,j) => i === j ? 1.6 : Math.abs(i-j) === 1 ? .1 : 0);
  const b = log('3×1×1 時間卷積 · 前一幀和後一幀能補什麼？', shape,
    '沿同一位置看三幀，權重依序 0.1、1.6、0.1。正式核是 4×4×3×1×1。手算把滑動的時間核寫成五欄矩陣，第一幀缺前一幀、最後一幀缺後一幀，都補 0。',
    ...product('五幀',taps,'時間特徵',a));
  const flat = activate(log,'時間卷積後',shape,b);
  return log('把時間收進通道，交給 2D 卷積', shape + ' → 1×20×288×512',
    '先換回 T、C 的順序，再將每幀的通道串起來。正式模型 5×4 = 20 欄，手算 5×1 = 5 欄，每列仍是同一格。數值不用重算。',
    ['每欄一幀',flat]);
}

const eye = (n, v) => grid(n,n,(i,j) => i===j?v:0);
const smoothEach = x => pack(unpack(x).map(p => filter(p,smooth)));

function stem(log, name, real, x, w, rule) {
  const z = log(name + ' · 3×3 入口卷積', real,
    rule + '示範用稀疏核，只有 3×3 中央的通道權重 W 非零，其他八個位置的權重全是 0。每列一格，欄數就是通道數。',
    ...product('輸入',w,'卷積',x));
  return activate(log,name,real.split(' → ').at(-1),z);
}

// Four tied expansion groups save space without dropping any term of the projection.
function mobile(log, label, x, realChannels, factor, fused) {
  const c = x[0].length;
  const shape = full(realChannels,factor);
  const hidden = full(4*realChannels,factor);
  const desc = '手算時把擴張的四組權重設為相同，四份輸出完全一樣，這裡列出一整份。';
  let h;
  if (fused) {
    const z = log(label + ' · Fused-MBConv 擴張', shape + ' → ' + hidden,
      desc + '一層 3×3 同時擴張和掃描鄰格。每組第 j 欄只讀輸入第 j 欄的九格，外圈補 0，其餘連線權重為 0。四組合起來，通道變四倍。',
      ['輸入',x], '→', ['共用核',smooth], '→', ['一組',smoothEach(x)]);
    h = activate(log, label + ' 擴張後',hidden,z);
  } else {
    const z = log(label + ' · MBConv 先用 1×1 擴張', shape + ' → ' + hidden,
      desc + '第一步只調整通道，完全不動位置。下一步才分開看各通道的鄰居。',
      ...product('輸入',eye(c,1.1),'一組',x));
    const u = activate(log,label + ' 擴張後',hidden,z);
    const depth = log(label + ' · Depthwise 3×3',hidden,
      '每欄各自折回一張圖，補零後用同一組九格權重，再攤回欄向量。這層不會把不同通道混在一起。',
      ['一組',u], '→', ['每欄的核',smooth], '→', ['一組卷積',smoothEach(u)]);
    h = activate(log,label + ' 逐通道卷積後',hidden,depth);
  }
  const w = eye(c,.04);
  const one = mm(h,w);
  const all = log(label + ' · 1×1 投影', hidden + ' → ' + shape,
    '四組各乘同一個投影矩陣，再把四份結果相加。這和將 W 上下疊四次、一次乘完相同。通道數回到原本大小。',
    ['一組',h], '·', ['W',w], '=', ['一份',one], '↵', ['一份',one], '×', ['份數',scalar(4)], '=', ['投影',scale(one,4)]);
  const z = scale(all,1.05);
  return log(label + ' · 把細節加回來',shape, bnRule + '投影後直接加回進入這個 block 的輸入。兩邊形狀要一樣，才能逐格相加。',
    ['投影',all],'×',['倍率',scalar(1.05)],'=',['BN',z],'↵',['原輸入',x],'+',['BN',z],'=',['殘差輸出',add(x,z)]);
}

function encode(book, flat) {
  const log = recorder(book, 'a-encoder');
  const skips = [];
  let x = flat;
  for (const [i,repeats] of [1,1,2].entries()) {
    const factor = 2 ** i;
    const name = `編碼 ${i+1}`;
    const shape = full(128,factor);
    x = stem(log,name,full(i===0?20:128,factor)+' → '+shape,x,eye(5,1.5),
      '先把球的變化映射到特徵通道。手算每級保留五欄，正式模型每級輸出 128 通道。');
    for (let n=1;n<=repeats;n++) x = mobile(log,`${name} · 第 ${n} 塊`,x,128,factor,true);
    skips.push(x);
    const small = pack(unpack(x).map(p => pool(p,2)));
    x = log(name + ' · 保留跳接，再做 MaxPool', shape+' → '+full(128,factor*2),
      '先把池化前的特徵留給解碼器，避免球的位置被抹掉。再將每欄折回方形，每個 2×2 區域取最大值，高和寬各減半。',
      ['跳接 X'+(i+1),x], '→', ['池化',small]);
  }
  const bottleneck = recorder(book, 'a-bottle');
  const w = cat(eye(5,1.5), eye(5,.75));
  x = stem(bottleneck,'瓶頸', full(128,8)+' → '+full(256,8),x,w,
    '現在一格涵蓋的範圍很大。複製出強弱兩組線索，正式版由 128 增至 256 通道，手算由 5 增至 10。');
  for (let n=1;n<=2;n++) x = mobile(bottleneck,`瓶頸 · 第 ${n} 塊`,x,256,8,true);
  return {x,skips};
}

function fuse(log, v, m, factor) {
  const shape = full(128,factor);
  const vGap = [tr(v).map(col => sum(col) / col.length)];
  const mGap = scalar(sum(m.flat()) / m.flat().length);
  const joint = log('SCG 通道閘 · 把這層的兩條線索接起來',shape + ' 和 ' + full(1,factor) + ' → 1×129',
    '把每一欄所有位置取平均，叫做全域平均池化（GAP）。視覺 V 的 128 個平均值和運動 M 的 1 個平均值排在一起，手算是 5 + 1。',
    ['V',v],'→',['GAP(V)',vGap],'↵',['M',m],'→',['GAP(M)',mGap],'↵',['接起來',cat(vGap,mGap)]);
  const w1 = [[1,0,0],[1,0,0],[0,1,0],[0,0,1],[0,0,1],[1,1,1]];
  const z = mm(joint,w1);
  const b1 = [[-.1,-.1,-.1]];
  const biased = add(z,b1);
  const h = log('SCG 通道閘 · 第一層線性投影與 ReLU', '1×129 · 129×64 → 1×64',
    '教學 W₁ 將五個視覺通道分成前、中、後三組，每組都加上 M 的平均值。加偏置後，ReLU 把負數設成 0。',
    ['接起來',joint],'·',['W₁',w1],'=',['Z',z],'↵',['Z',z],'+',['b₁',b1],'=',['加偏置',biased],'↵',['ReLU',map(biased,t=>Math.max(0,t))]);
  const w2 = [[1,1,0,0,0],[0,0,1,0,0],[0,0,0,1,1]];
  const b2 = [[-.25,-.25,-.25,-.25,-.25]];
  const q = mm(h,w2);
  const gc = log('SCG 通道閘 · 每個通道分到一個權重', '1×64 · 64×128 → 1×128×1×1',
    '第二層把輸出還原成每個視覺通道各一個分數。加偏置後套 sigmoid，得到每欄共用的權重。',
    ['ReLU',h],'·',['W₂',w2],'=',['Z',q],'↵',['Z',q],'+',['b₂',b2],'=',['加偏置',add(q,b2)],'↵',['g_c',map(add(q,b2),sigmoid)]);
  const mean = square(v.map(r => sum(r) / r.length));
  const w = [[0,.25,0],[.25,3,.25],[0,.25,0]];
  const projected = filter(mean,w);
  const gs = log('SCG 空間閘 · 每個位置分到一個權重',shape + ' → ' + full(1,factor),
    '重現程式在同一位置平均 V 的通道，做補零 3×3 卷積，加偏置 −0.3 再過 sigmoid。論文式 (7) 印的是卷積 M，這裡依公開程式使用 V 的通道平均。',
    ['通道平均',mean],'→',['核',w],'→',['卷積',projected],'+',['偏置',scalar(-.3)],'=',['Z',map(projected,v=>v-.3)],'↵',['g_s',map(projected,v=>sigmoid(v-.3))]);
  const s = tr(row(gs));
  const location = map(v,(n,i)=>n*s[i][0]);
  const gated = log('SCG · 兩道閘門一起用',shape,
    '把空間閘攤成一欄，橫向複製到每個通道。通道閘只有一列，向下複製到每個位置。這種自動對齊叫做廣播。',
    ['V',v],'⊙',['g_s',s],'=',['位置加權',location],'↵',['位置加權',location],'⊙',['g_c',gc],'=',['雙重加權',map(location,(n,i,j)=>n*gc[0][j])]);
  const dw = smoothEach(gated);
  const pw = grid(5,5,(i,j) => i === j ? .25 : .01);
  const mix = log('SCG · 先混合鄰格，再混合通道', shape,
    '混合模組 N 先做逐通道 3×3 卷積，再做 1×1 投影。兩個偏置都設為 0。對角線權重較大，其餘通道也能出一點力。',
    ['雙重加權',gated],'→',['逐通道核',smooth],'→',...product('Depthwise',pw,'N',dw));
  return log('SCG · 加回這層的視覺輸入',shape,
    '即使運動提示很弱，原來的 V 仍有一條直通的路。把 N 算出的調整量逐格加上去。',
    ['V',v],'+',['N',mix],'=',['V 輸出',add(v,mix)]);
}

function decode(book, encoded, priors) {
  let x = encoded.x;
  for (const [i,m] of priors.entries()) {
    const log = recorder(book,'a-decode'+(i+1));
    const s = 4 / 2 ** i;
    const count = i===0 ? 256 : 128;
    const skip = encoded.skips[2-i];
    const up = pack(unpack(x).map(p => grid(2*p.length,2*p.length,(i,j) => p[i>>1][j>>1])));
    const joined = log(`解碼 ${i+1} · 放大兩倍，找回細節`,
      full(count,2*s)+' → '+full(count,s)+'，接上跳接後 '+full(count+128,s),
      '最近鄰上採樣把每格複製成 2×2。再接上相同尺寸的編碼特徵。左右拼欄可以同時保留大範圍的線索與原本的位置細節。',
      ['較粗特徵',x],'→',['放大',up],'↵',['跳接 X'+(3-i),skip],'→',['拼接',cat(up,skip)]);
    const weight = [...eye(5,.08), ...(i===0?eye(5,.04):[]), ...eye(5,1.5)];
    const y = stem(log,'解碼 '+(i+1),full(count+128,s)+' → '+full(128,s),joined,weight,
      '細節主要靠同尺度的跳接。較粗的特徵只佔一小部分，讓模糊的亮點不容易擴散。');
    const v = mobile(log,'解碼 '+(i+1),y,128,s,false);
    x = fuse(log,v,m,s);
  }
  return x;
}

function predict(book, x) {
  const log = recorder(book,'a-head');
  const real = full(5,1);
  const scores = log('1×1 預測頭 · 每格輸出五個分數',full(128,1) + ' → ' + real,
    '同一位置的所有通道投影成五個分數，依序對應五幀。正式權重攤平成 128×5，教學權重為 5×5。',
    ...product('解碼特徵',eye(5,10),'分數',x));
  const bias = [Array(5).fill(-2)];
  const z = log('先加偏置，再判斷這格有多像球', real,
    '每列都加上相同的五個偏置。背景附近原先接近 0 的分數，現在會變成負值。',
    ['分數',scores],'+',['b',bias],'=',['logits',map(scores,(v,i,j)=>v+bias[0][j])]);
  const probs = log('Sigmoid · 各位置獨立評分', real,
    '對每個值算 1/(1+exp(−z))。這些格子可以一起亮起來，不需要像 softmax 那樣加總成 1。',
    ['logits',z],'→',['分數圖',map(z,sigmoid)]);
  const heatmaps = unpack(probs);
  log('把每一欄折回一張圖',real,
    '欄位決定幀號，列號決定位置。每 8 格換行，得到五張 8×8 教學熱圖。模型的推論到這裡結束。',
    ...series('熱圖',heatmaps));
  return heatmaps;
}

export function nycu(frames, background) {
  const book = {};
  const x = prepare(book, frames, background);
  const priors = motionPrompt(book, x);
  const encoded = encode(book, spacetime(book, x));
  const output = decode(book, encoded, priors);
  const heatmaps = predict(book, output);
  return {book, heatmaps, motion:priors[2]};
}
