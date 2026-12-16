// 779d78f, MDD → V2 backbone/neck → R_STRHead. All weights below are for hand calculation.
import {seq, grid, tr, sum, map, add, mul, scale, cat, sub, mm, sigmoid, recorder, softmax, weights}
  from '../../../../javascripts/lesson-math.js';

const relu = x => map(x,v=>Math.max(0,v));
const square = flat => grid(8,8,(r,c)=>flat[8*r+c]);
const pixels = channels => tr(channels.map(x=>x.flat()));
const bias = (x,b) => map(x,(v,i,j)=>v+b[0][j]);
const size = (c,d=1) => '1×'+c+'×'+(288/d)+'×'+(512/d);
const mono = size(1), maps = size(3), tokens = '1×1728×256';

function motion(frames,book) {
  let log = recorder(book,'b-input');
  const w = [[.299],[.587],[.114]];
  const rgb = frames.map((frame,i) => {
    const raw = frame.flat();
    return log('第 '+(i+1)+' 幀 RGB',size(3)+' → '+size(3),
      '把每幀的像素由左到右、由上到下排成列，欄是紅、綠、藍。先除以 255，讓亮度落在 0 到 1 之間。',
      ['RGB 原值',raw],'÷',['尺度',[[255]]],'=',['RGB'+(i+1),scale(raw,1/255)]);
  });
  log('先把三幀放在一起',size(3)+' × 3 → '+size(9),
    '同一列的九個數字，依序是前、中、後三幀的 RGB。稍後只替運動分支算亮度，原本的顏色還要用。', ['三幀 RGB',cat(...rgb)]);
  const y = rgb.map((frame,i) => {
    const col = mm(frame,w), image = square(col.flat());
    return log('第 '+(i+1)+' 幀的亮度',size(3)+' → '+mono,
      '三個色彩通道加權後只剩一欄。按原順序折回方格，就能比較同一位置有沒有變亮。',
      ['RGB'+(i+1),frame],'·',['權重',w],'=',['亮度',col],'→',['Y'+(i+1),image]);
  });
  log = recorder(book,'b-mdd');
  const a=.2, b=.15, k=5/(.45*Math.abs(Math.tanh(a))+1e-6), m=.6*Math.tanh(b);
  log('亮度差要多大才算明顯？',mono+' → '+mono,
    '這裡借用 SDK 的初始值 a、b 示範，四張圖共用。斜率 k = 5 ÷ (0.45 × |tanh(a)| + 0.000001)，門檻 m = 0.6 × tanh(b)。',
    ['a、b',[[a,b]]],'→',['tanh(a)、tanh(b)',[[Math.tanh(a),Math.tanh(b)]]],'→',['k、m',[[k,m]]]);
  const polarity = [0,1].flatMap(t => {
    const pair = t===0?'12':'23';
    const delta = log('第 '+(t+1)+' → '+(t+2)+' 幀的變化',mono+' → '+mono,
      '以後一幀減前一幀。直接取絕對值會丟掉正負號，分不清亮點可能從哪裡來、往哪裡去。',
      ['Y'+(t+2),y[t+1]],'−',['Y'+(t+1),y[t]],'=',['Δ'+pair,add(y[t+1],scale(y[t],-1))]);
    return [1,-1].map(sign=>{
      const name = pair+(sign===1?'⁺':'⁻');
      const signed = scale(delta,sign), p = relu(signed), shift = map(p,v=>v-m), z = scale(shift,k);
      return log(name+' · '+(sign===1?'變亮':'變暗'),mono+' → '+mono,
        'ReLU 只保留正數。扣掉門檻、乘上斜率，再算 σ(z) = 1 ÷ (1 + exp(−z))。即使變化量為零，權重仍約有 0.0065。',
        ['Δ',delta],'×',['方向',[[sign]]],'=',['有號差',signed],'→',['ReLU',p],'↵',
        ['P',p],'−',['m',[[m]]],'=',['差',shift],'↵',['差',shift],'×',['k',[[k]]],'=',['z',z],'→',['A'+name,map(z,sigmoid)]);
    });
  });
  const input = log('把四張運動圖插回去',size(9)+' 和 '+size(4)+' → '+size(13),
    '每列都按 RGB₁、A12⁺、A12⁻、RGB₂、A23⁺、A23⁻、RGB₃ 排。三張彩圖提供外觀，兩對亮暗圖保留移動線索。',
    ['X',cat(rgb[0],pixels(polarity.slice(0,2)),rgb[1],pixels(polarity.slice(2)),rgb[2])]);
  return {input,polarity};
}

// Rows are pixels, columns are channels. The toy 3×3 kernel is an outer product
// S[dy,dx] * W[in,out]; this is one convolution, with no activation in the middle.
const diag = gain => grid(3,3,(i,j)=>i===j?gain:0);
const first = [
  [.0598,0,0],[.1174,0,0],[.0228,0,0],
  [0,.5,0],[1,0,0],
  [0,.0598,0],[0,.1174,0],[0,.0228,0],
  [0,0,1],[0,.5,0],
  [0,0,.0598],[0,0,.1174],[0,0,.0228],
];
function conv(log,id,x,inC,outC,d,w) {
  const real = size(inC,d)+' → '+size(outC,d);
  const name = 'Conv '+id;
  const blur = [1,3,5,8].includes(id);
  const kernel = blur ? [[0,.025,0],[.025,.9,.025],[0,.025,0]] : [[0,0,0],[0,1,0],[0,0,0]];
  const z = mm(x,w);
  log(name+' · 通道混合',real+'，核 '+outC+'×'+inC+'×3×3',
    '手算卷積核的每一片是「空間核 S × 對應的通道係數 W」。先把同一格的通道相乘加總，再處理鄰格。'+
    (id===1?'三欄分別看前幀變暗、中幀先亮後暗、後幀變亮，另加各幀亮度的兩成。':'每列是一個空間位置。')+
    (blur?'':'這層 S 只有中心是 1，所以混合結果就是卷積輸出。'),
    ['空間核 S',kernel],'↵',['輸入',x],'·',['W',w],'=',['混合',z]);
  let u = z;
  if (blur) {
    const n = 8/d, filter = tr([kernel.flat()]);
    const columns = seq(3,c=>{
      const neighborhoods = grid(n*n,9,(i,j)=>{
        const r = Math.floor(i/n)+Math.floor(j/3)-1, col = i%n+j%3-1;
        return r<0||r>=n||col<0||col>=n ? 0 : z[r*n+col][c];
      });
      return log(name+' · 空間卷積，通道 '+(c+1),size(outC,d),
        '邊界補一圈 0，步長 1。每一小窗的九格按橫排攤平，和同樣順序的核相乘。三個通道結果併排，送入 ReLU。',
        ['九格',neighborhoods],'·',['S',filter],'=',['卷積值',mm(neighborhoods,filter)]);
    });
    u = cat(...columns);
  }
  const pos = relu(u);
  const mean = [Array(3).fill(id===1 ? .3 : id===17 ? .12 : 0)];
  const variance = [[1,1,1]], denom = map(variance,v=>Math.sqrt(v+1e-5));
  const centered = bias(pos,scale(mean,-1));
  const normalized = map(centered,(v,i,j)=>v/denom[0][j]);
  return log(name+' · ReLU 和 BN',size(outC,d)+'，統計量各 '+outC+'×1×1',
    '先把負值截為零。推論時用固定的平均 μ 和變異數 v，分母是 √(v + 0.00001)。每欄 γ = 1、β = 0，所以標準化後的數字直接送出。'+
    (id===1?'這裡的 μ = 0.3，讓靜止的白線下一層被壓掉。':id===17?'此處 μ = 0.12 讓背景可以留下負分。':''),
    ['卷積值',u],'→',['ReLU',pos],'↵',['ReLU',pos],'−',['μ',mean],'=',['扣平均',centered],'↵',
    ['v',variance],'→',['分母',denom],'↵',['扣平均',centered],'÷',['分母',denom],'=',['輸出',normalized]);
}

function down(log,x,c,d) {
  const n = 8/d;
  const pooled = grid(n*n/4,3,(i,k)=>{
    const p = Math.floor(i/(n/2))*2*n + 2*(i%(n/2));
    return Math.max(...[0,1,n,n+1].map(j=>x[p+j][k]));
  });
  return log('縮小一半 · MaxPool '+(1+Math.log2(d)),size(c,d)+' → '+size(c,2*d),
    '各通道分開看。先折回 '+n+'×'+n+'，每個不重疊的 2×2 方格取最大值。小亮點留下了，但確切位置要靠跳接找回。',
    ['池化前',x],'→',['池化後',pooled]);
}

function up(log,x,skip,c,d) {
  const n = 4/d;
  const interpolation = grid(2*n,n,(i,j)=>{
    const coord = i*(n-1)/(2*n-1);
    return Math.max(0,1-Math.abs(coord-j));
  });
  const columns = tr(x).map((values,k)=>{
    const image=grid(n,n,(r,c)=>values[n*r+c]);
    const vertical=mm(interpolation,image), horizontal=mm(vertical,tr(interpolation));
    log('雙線性放大 · 通道 '+(k+1),size(2*c,2*d)+' → '+size(2*c,d),
      'align_corners 開啟，兩端對齊。放大後第 i 格對應原座標 i × ('+n+'−1) ÷ ('+(2*n)+'−1)，兩側按距離分配權重。先拉高，再拉寬。',
      ['L',interpolation],'·',['原圖',image],'=',['拉高',vertical],'↵',
      ['拉高',vertical],'·',['Lᵀ',tr(interpolation)],'=',['放大',horizontal]);
    return horizontal.flat();
  });
  const enlarged = tr(columns);
  return log('接回同解析度的細節',size(2*c,d)+' 和 '+size(c,d)+' → '+size(3*c,d),
    '左三欄是剛放大的粗輪廓，右三欄來自編碼器的跳接。沿通道拼接，兩邊的線索都保留。',
    ['放大',enlarged],['跳接',skip],'→',['併排',cat(enlarged,skip)]);
}

function visual(input,book) {
  let log = recorder(book,'b-encoder');
  const skips = [];
  let x = input, inC = 13;
  // Finest to coarsest, then the return path with its three skip connections.
  for (const [d,ids] of [[1,[1,2]],[2,[3,4]],[4,[5,6,7]],[8,[8,9,10]]]) {
    const c = 64*d;
    for (const id of ids) {
      x = conv(log,id,x,inC,c,d,id===1?first:diag(1));
      inC = c;
    }
    if (d<8) {
      skips.push(x);
      x = down(log,x,c,d);
    }
  }
  log = recorder(book,'b-decoder');
  for (const [d,ids] of [[4,[11,12,13]],[2,[14,15]],[1,[16,17]]]) {
    const c = 64*d;
    x = up(log,x,skips.pop(),c,d);
    const coarse = d===1 ? .05 : .3;
    const both = [...diag(coarse),...diag(1-coarse)];
    for (const id of ids) {
      const merge = id===ids[0];
      x = conv(log,id,x,merge?3*c:c,c,d,merge?both:diag(1));
    }
  }
  return x;
}

function gate(x,polarity,book) {
  const log = recorder(book,'b-draft');
  const w = diag(4);
  const logits = log('用 1×1 卷積畫出草稿',size(64)+' → '+maps,
    '每個位置都乘同一組權重，三欄對應三幀。此處是可以小於零的分數，先不要套 sigmoid。',
    ['解碼特徵',x],'·',['W',w],'=',['草稿分數',mm(x,w)]);
  return tr(logits).map((col,i)=>{
    const image = square(col);
    const gate = i===0?[[1]]:polarity[2*i-2];
    const gated = i===0?image:mul(image,gate);
    return log('第 '+(i+1)+' 幀的運動閘門',mono+' → '+mono,
      i===0?'第一幀缺少前一張的增亮圖，原樣保留。':'這次只乘這段的增亮圖。若球被遮住，增亮很弱，草稿分數可能被拉近零。變暗圖已在前面的編碼器派上用場。',
      ['草稿',image],'⊙',[['保留','A12⁺','A23⁺'][i],gate],'=',['門控後',gated]);
  });
}

const quadrant = j => 2*Math.floor(j/8)+Math.floor(j%4/2);
function patches(draft,book) {
  const log = recorder(book,'b-patch');
  // One 4×4 patch per row, ordered by frame and then by (patch y, patch x).
  const rows = grid(12,16,(i,j)=>{
    const p = i%4;
    return draft[Math.floor(i/4)][4*Math.floor(p/2)+Math.floor(j/4)][4*(p%2)+j%4];
  });
  const w = grid(16,4,(i,j)=>quadrant(i)===j ? .25 : 0);
  const embedded = log('切成小塊，三幀共用一組卷積核',maps+' → 3 張 1×256×18×32 → 3 組 576×256',
    '實際每幀切 16×16、不重疊，每一塊投影成 256 個數。手算把 8×8 切四塊，每塊 4×4 攤成一列，依左上、右上、左下、右下排列。W 取四個象限的平均，偏置全為 0。每四列換一幀。',
    ['小塊',rows],'·',['W',w],'=',['投影',mm(rows,w)]);
  const spatial = [[.1,.1,0,0],[.1,-.1,0,0],[-.1,.1,0,0],[-.1,-.1,0,0]];
  const temporal = [[0,0,.1,-.1],[0,0,0,0],[0,0,-.1,.1]];
  const xy = seq(12,i=>spatial[i%4]), t = seq(12,i=>temporal[Math.floor(i/4)]);
  const withSpace = add(embedded,xy);
  return log('記住這一塊在哪裡、來自哪一幀','空間 1×576×256，時間 1×3×256 → '+tokens,
    '每幀重用同四列空間向量，同一幀的時間向量重複四遍。把兩張表都展開後，依序相加。實際把三組 576 列串成 1728 列，手算共 12 列。',
    ['空間表',spatial],['時間表',temporal],'↵',
    ['投影',embedded],'+',['空間',xy],'=',['含位置',withSpace],'↵',
    ['含位置',withSpace],'+',['時間',t],'=',['X',add(withSpace,t)]);
}

// This SDK uses PyTorch's default post-LayerNorm with eps=1e-5, unlike the Qwen examples.
function postNorm(log,name,x,y){
  const r = add(x,y);
  const mu = r.map(row=>[sum(row)/row.length]);
  const centered = map(r,(v,i)=>v-mu[i][0]);
  const squared = mul(centered,centered);
  const variance = squared.map(row=>[sum(row)/row.length]);
  const den = map(variance,v=>Math.sqrt(v+1e-5));
  log(name+' · 先相加，再扣平均',tokens,
    '讓原始線索走捷徑加回結果。每塊有自己的一列，LayerNorm 只對同列的特徵取平均。',
    ['原輸入',x],'+',['新增',y],'=',['R',r],'↵',
    ['R',r],'−',['列平均',mu],'=',['差',centered]);
  return log(name+' · LayerNorm',tokens,
    '把差平方，對每列取平均得到 v。除以 √(v + 0.00001)，避免不同列的尺度相差太大。此處 γ 全為 1，β 全為 0。',
    ['差',centered],'⊙',['差',centered],'=',['平方',squared],'→',['v',variance],'→',['分母',den],'↵',
    ['差',centered],'÷',['分母',den],'=',['正規化',map(centered,(v,i)=>v/den[i][0])]);
}

function transformer(x,book,layer) {
  const log = recorder(book,'b-attn'+layer);
  const seed = 100*layer, real = '1×1728×128', scores = '1×1728×1728';
  const [q,k,v] = ['Q','K','V'].map((name,i)=>{
    const w = weights(4,4,seed+i,.4);
    return log('第 '+layer+' 層 · '+name+' 投影','1728×256 · 256×256 → 1728×256',
      ['每一列想找什麼？','這一列可用什麼特徵和別人配對？','找到了之後，要帶走哪些資訊？'][i]+
      '左半欄給第一頭，右半欄給第二頭。手算的投影偏置設為 0。',
      ['X',x],'·',['W'+name,w],'=',[name,mm(x,w)]);
  });
  const heads = seq(2,h=>{
    const label = '頭 '+(h+1);
    const [qh,kh,vh]=[q,k,v].map(m=>sub(m,2*h,2));
    const affinity = mm(qh,tr(kh));
    log(label+' · 跟所有位置比對',real+' · 1×128×1728 → '+scores,
      '每列查詢可以比對前、中、後三幀的所有小塊。SDK 合起來算，一次就能看見隔幀且位置不同的球。',
      ['Q',qh],'·',['Kᵀ',tr(kh)],'=',['相似度',affinity]);
    const scaled = log(label+' · 控制分數大小',scores,
      '除以每頭寬度的平方根，避免動不動就只選一個位置。原尺寸除以 √128，手算除以 √2。',
      ['相似度',affinity],'÷',['√d',[[Math.sqrt(2)]]],'=',['分數',scale(affinity,1/Math.sqrt(2))]);
    const prob = softmax(log,label,scores,scaled);
    return log(label+' · 帶回別幀的線索',scores+' · 1×1728×128 → '+real,
      '每列注意力權重總和是 1。拿它混合 V，各塊就能參考畫面裡其他位置的內容。',
      ['P',prob],'·',['V',vh],'=',['讀出',mm(prob,vh)]);
  });
  const both = cat(...heads), wo = weights(4,4,seed+3,.25);
  const attn = log('兩頭合併，投影回原寬度','1728×256 · 256×256 → 1728×256',
    '依照頭 1、頭 2 的順序並排，再讓兩邊交換線索。手算的偏置全為 0。',
    ['並排',both],'·',['Wₒ',wo],'=',['注意力輸出',mm(both,wo)]);
  const u = postNorm(log,'注意力後',x,attn);
  const w1 = weights(4,16,seed+4,.2), w2 = weights(16,4,seed+5,.2);
  const wide = mm(u,w1);
  const f = log('FFN · 先展寬，保留正值','1728×256 · 256×1024 → 1728×1024',
    '每列各自再加工。先展成四倍寬度，讓不同組合有機會被挑出來，ReLU 再把負數壓到零。兩次線性層的教學偏置都是 0。',
    ['U',u],'·',['W₁',w1],'=',['展寬',wide],'→',['ReLU',relu(wide)]);
  const out = log('FFN · 收回原來寬度','1728×1024 · 1024×256 → 1728×256',
    '恢復原本的欄數，就能和前一個 LayerNorm 的輸出相加。',
    ['ReLU',f],'·',['W₂',w2],'=',['FFN',mm(f,w2)]);
  return postNorm(log,'FFN 後',u,out);
}

function refine(draft,x,book) {
  const log = recorder(book,'b-head');
  const w = grid(4,16,(i,j)=>quadrant(j)===i ? .2 : 0);
  const b = [Array(16).fill(-.45)];
  const projected = mm(x,w);
  const channels = log('把每個 token 變成一小塊的修正值',tokens+' → 3 組 1×256×18×32 → 3 組 1×256×18×32',
    '將每幀的 token 放回原格，再做 1×1 卷積。這裡把格子排成橫列一起算。手算一塊輸出 16 欄，對應 4×4 格，偏置略為負值，讓少了證據的背景降分。',
    ['第 4 層輸出',x],'·',['W',w],'=',['投影',projected],'↵',
    ['投影',projected],'+',['b',b],'=',['殘差通道',bias(projected,b)]);
  return draft.map((image,t)=>{
    const block = channels.slice(t*4,t*4+4);
    const delta = grid(8,8,(r,c)=>block[Math.floor(r/4)*2+Math.floor(c/4)][4*(r%4)+c%4]);
    log('第 '+(t+1)+' 幀 · PixelShuffle','1×256×18×32 → '+mono,
      '實際每 256 欄還原成 16×16 個像素。手算把每列 16 欄按橫排填進 4×4 格，再將四塊依左上、右上、左下、右下拼回。這一步只換位置。',
      ['這一幀的四塊',block],'→',['Δ',delta]);
    const corrected = add(image,delta);
    return log('第 '+(t+1)+' 幀 · 修正後才轉成熱圖',mono+'，三幀合併 '+maps,
      '用原來的門控草稿加修正值，再算 1 ÷ (1 + exp(−z))。若背景的草稿被閘門拉近零，負的修正就能推開它和 0.5 門檻的距離。',
      ['門控草稿',image],'+',['Δ',delta],'=',['z',corrected],'→',['熱圖',map(corrected,sigmoid)]);
  });
}

export function tang(frames) {
  const book = {};
  const {input,polarity} = motion(frames,book);
  const draft = gate(visual(input,book),polarity,book);
  let x = patches(draft,book);
  for(let layer=1;layer<=4;layer++) x = transformer(x,book,layer);
  return {book,polarity,draft,heatmaps:refine(draft,x,book)};
}
