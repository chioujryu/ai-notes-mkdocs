// These are the inference paths of TrackNetBeta, including the four-head readout.
// Each drawing uses the same step IDs as the reader. A collapsed block keeps
// its currently selected child as the link target when switching to the overview.
const diagrams = [
  {draw: model, steps: ['story','input','pyramid'], title: '圖 1　TrackNetV6 Beta 全貌'},
  {draw: encoder, steps: ['e1','e2','e3','e4','e5'], title: '圖 2　VGG16-BN 編碼器'},
  {draw: wavelets, steps: ['haar','wave','fusion'], title: '圖 3　小波分解與仿射融合'},
  {draw: prediction, steps: ['cscp','keys','scores','gate'], title: '圖 4　CSCP 跨尺度預測'},
  {draw: correction, steps: ['pcc','correct'], title: '圖 5　PCC 上下文校正'},
  {draw: solver, steps: ['am2','am3','am4','ab4'], title: '圖 6　LMM 多步解碼'},
  {draw: readout, steps: ['heads','heat','coords'], title: '圖 7　四個輸出頭與球心'}
];

function diagram(step, overview) {
  return overview ? diagrams[0] : diagrams.find(d => d.steps.includes(step));
}

export function caption(step, overview = false) {
  return diagram(step, overview).title;
}

const ink = '#142e46', stroke = '#46637b', accent = '#ac450c';
const blue = '#e6f1fd', mint = '#dcf3ee', violet = '#f0ecfa', plain = '#ffffff';

function label(x, y, value, size = 14, weight = 600, math = false) {
  return `<text x="${x}" y="${y}" dy=".34em" fill="${ink}" font-size="${size}" font-weight="${weight}"
      ${math ? 'font-family="Cambria,Times New Roman,serif"' : ''}>${value}</text>`;
}

function rect(x, y, w, h, fill, attr = '') {
  return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="3" fill="${fill}" stroke="${stroke}" ${attr}/>`;
}

function group(x, y, w, h) {
  return rect(x,y,w,h,'#f8fafc','stroke-dasharray="5 4"');
}

function op(x,y,symbol) {
  return `<circle cx="${x}" cy="${y}" r="11" fill="white" stroke="${ink}" />` +
    label(x,y,symbol,18,500,true);
}

function layers(x, y, width, height, count, fill) {
  return Array.from({length:count}, (_,i) =>
    `<path d="M${x+i*4} ${y-i*2}l${width} -4v${height}l-${width} 4Z" stroke="${stroke}" fill="${fill}"/>`
  ).join('');
}

// A repeated decoder stage has the same substeps. Keep its stage on diagram clicks.
const periods = {cscp:2,gate:2,pcc:4};
export function groupIndex(step, current, slot) {
  const length = periods[step];
  return (length ? current - current % length : 0) + slot;
}

export function figure(step, overview = false, index = 0) {
  const {title, draw} = diagram(step, overview);
  const id = `tn-${draw.name}-${step}`;
  const arrow = d => `<path d="${d}" fill="none" stroke="${stroke}" stroke-width="1.4"
    stroke-linejoin="round" marker-end="url(#${id}-arrow)"/>`;
  const down = (x,y,end) => arrow(`M${x} ${y}V${end-1}`);
  function link(steps,x,y,w,h,fill,name,body,slot) {
    const local = periods[step] ? index % periods[step] : index;
    const active = steps.includes(step) && (slot===undefined || Math.min(local,1)===slot);
    const target = active ? step : steps[0];
    return `<a href="#${target}" data-target="${target}" aria-label="${name}" ${slot===undefined?'':'data-slot="'+slot+'"'} ${active?'aria-current="step"':''}>
      ${rect(x,y,w,h,fill,'class="outline"')}
      ${body}
      ${active ? `<path fill="${accent}" d="M${x+2} ${y+h/2-5}l6 5-6 5Z"/>` : ''}
    </a>`;
  }
  function block(step,x,y,w,h,fill,name,detail='',slot) {
    return link([step],x,y,w,h,fill,name,
      label(x+w/2,y+h/2-(detail?9:0),name) + (detail ? label(x+w/2,y+h/2+9,detail,13,500) : ''),slot);
  }

  const {description, body} = draw({arrow,down,link,block});
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 370 466" width="100%" id="${id}"
      text-anchor="middle" role="group" aria-labelledby="${id}-title" aria-describedby="${id}-desc">
    <title id="${id}-title">${title}</title>
    <desc id="${id}-desc">${description}</desc>
    <defs>
      <marker id="${id}-arrow" viewBox="0 0 8 8" markerWidth="7" markerHeight="7"
          markerUnits="userSpaceOnUse" refX="8" refY="4" orient="auto">
        <path d="M0 0L8 4 0 8Z" fill="${stroke}"/>
      </marker>
    </defs>
    <style>
      #${id} { display:block; font-family:Arial,"Microsoft JhengHei","PingFang TC",sans-serif }
      #${id} a { cursor:pointer; text-decoration:none; }
      #${id} a[aria-current] .outline { stroke:${accent}; stroke-width:2.7; fill:#ffebc9 }
      #${id} a:hover .outline { stroke:#13706b; stroke-width:2.2 }
      #${id} a:focus-visible .outline { stroke:${ink}; stroke-width:2.7; stroke-dasharray:5 3 }
    </style>
    ${body}
  </svg>`;
}

const shapes = ['64 × 288 × 512','128 × 144 × 256','256 × 72 × 128','512 × 36 × 64','512 × 18 × 32'];
const passes = [
  ['am2', 'AB¹ → AM²', '36 × 64'],
  ['am3', 'AB² → AM³', '72 × 128'],
  ['am4', 'AB³ → AM⁴', '144 × 256'],
  ['ab4', 'AB⁴', '144 × 256']
];

function model({arrow,down,link,block}) {
  let body =
    link(['story'],23,5,68,42,mint,'三幀球賽',layers(34,20,9,17,3,'#65b2a4')+label(70,26,'三幀',13)) +
    arrow('M91 26H103') +
    block('input',104,5,62,42,blue,'BGR','9 ch') +
    group(17,61,155,269) + group(193,61,156,269) +
    block('pyramid',25,67,139,24,plain,'VGG16-BN') + down(135,47,67) + down(94,91,98) +
    label(271,79,'LMM 解碼器') +
    block('heads',201,98,140,39,blue,'四頭融合','12 → 3 ch') +
    block('heat',196,5,78,42,mint,'熱圖','3 張') +
    arrow('M324 98V54H235V48') +
    arrow('M274 26H286') +
    block('coords',287,5,60,42,plain,'球心','(x, y)');
  for (let i=0; i<5; i++) {
    const y = 98+i*46;
    body += link(['e'+(i+1)],25,y,139,39,blue,'E'+(i+1),
      layers(36,y+14+i,12-i*2,19-i*2,2+i,'#83b6e4') +
      label(108,y+11,'E'+(i+1)) + label(108,y+28,shapes[i],13,500));
    if (i === 0) continue;
    const [step,title,size] = passes[4-i];
    body += down(94,y-7,y) +
      arrow(`M164 ${y+19}H200`) +
      block(step,201,y,140,39,violet,title,size) +
      arrow(`M271 ${y}v-7`) +
      arrow(`M341 ${y+19}H360V117H342`);
    if (i !== 4) {
      body += arrow(`M25 ${y+19}H8V365H24`) +
        arrow(`M183 ${y+19}v33h17`);
    }
  }
  body += arrow('M116 321V337H233V343') +
    link(['haar','wave'],25,344,138,44,mint,'Haar 小波分解',
      label(94,357,'Haar DWT') + label(94,376,'E2、E3、E4',13,500)) +
    arrow('M163 366H200') +
    block('fusion',201,344,140,44,mint,'仿射融合','64 × 18 × 32') +
    arrow('M271 344V322') +
    group(17,401,332,59) +
    label(183,415,'解碼器內部　·　前三階段含校正',13,500) +
    link(['cscp','keys','scores','gate'],25,429,138,25,blue,'CSCP 跨尺度預測',label(94,441,'CSCP 預測')) +
    arrow('M163 441H200') +
    link(['pcc','correct'],201,429,140,25,violet,'PCC 上下文校正',label(271,441,'PCC 校正'));
  return {description:'三幀 BGR 依序通過五組卷積。E2 到 E4 的小波特徵與 E5 融合，由下往上解碼，四個輸出頭合併成三張熱圖。',body};
}

function encoder({down,link,block}) {
  let body = block('input',17,5,336,32,plain,'三幀沿通道拼接　9 × 288 × 512') + down(185,37,54);
  const copies = [2,2,3,3,3];
  for (let i=0; i<5; i++) {
    const y = 54+i*82;
    body += link(['e'+(i+1)],17,y,336,54,blue,'E'+(i+1)+' 卷積群',
      layers(32,y+18+i*2,28-i*3,31-i*4,i+2,'#83b6e4') +
      label(93,y+27,'E'+(i+1),17,700,true) +
      label(226,y+18,'(3×3 Conv · BN · ReLU) × '+copies[i]) +
      label(226,y+37,shapes[i],14,500));
    if (i<4) body += down(185,y+54,y+82) + label(265,y+68,'2×2 MaxPool / 2',13,500);
  }
  body += down(185,436,448) + label(185,455,'E2–E4 至小波支路　·　E5 至全域支路',13,500);
  return {description:'五個階段各有二、二、三、三、三組卷積，階段間做四次最大池化。尺寸順序為通道、高、寬。',body};
}

function wavelets({arrow,down,link,block}) {
  const body =
    block('e4',15,5,231,40,blue,'E4、E3、E2 各走一次','1×1 Conv → 64 ch') +
    block('e5',258,5,98,40,blue,'E5','512 ch') +
    down(130,45,61) +
    link(['haar'],15,61,231,94,mint,'Haar 二維分解',
      label(130,77,'Haar DWT　·　2×2') +
      ['LL','LH','HL','HH'].map((band,i) =>
        rect(28+i*53,93,46,29,i?'#c6e3f6':'#abe3d9') +
        label(51+i*53,108,band,15,600,true)).join('') +
      label(130,139,'4 × 64 ch　·　高寬各減半',13,500)) +
    down(130,155,173) + arrow('M15 26H5V274H119') +
    link(['wave'],15,173,231,78,mint,'四頻帶串接與編碼',
      label(130,190,'Concat　256 ch') +
      label(130,212,'3×3 Conv → 64 ch') +
      label(130,233,'LeakyReLU',14,500)) +
    down(130,251,263) + label(62,261,'3×3 / 2',13,500) + op(130,274,'+') +
    down(130,285,300) +
    rect(15,300,231,78,plain) +
    label(130,316,'g₁   18 × 32　維持原尺寸',13,500) +
    label(130,338,'g₂   36 × 64　2×2 / 2',13,500) +
    label(130,360,'g₃   72 × 128　2×2 / 4',13,500) +
    down(307,45,92) +
    link(['fusion'],258,92,98,75,blue,'E5 全景卷積',
      label(307,107,'1×1 Conv',13) + label(307,129,'3×3 Conv',13) +
      label(307,150,'BN · ReLU',13,500),0) +
    down(307,167,208) +
    rect(258,208,98,81,mint) +
    label(307,225,'全域平均',14) + label(307,248,'1×1 MLP',14) +
    label(307,271,'ω，β',16,600,true) +
    down(130,378,396) + down(307,289,396) +
    link(['fusion'],15,396,341,64,mint,'三路串接並做仿射融合',
      label(185,413,'[g₃, g₁, g₂] → 1×1 Conv → F') +
      label(185,440,'Y₁ = F ⊙ (1 + ω) + β',18,600,true),1);
  return {description:'E4、E3、E2 都做 Haar 和步幅二殘差，各自對齊至 18×32。E5 決定 64 個通道的縮放量及偏移量。',body};
}

function prediction({arrow,down,link,block}) {
  const body =
    block('cscp',37,5,296,32,plain,'F = X + Y　·　同尺度相加','',0) +
    arrow('M185 37V49H103V63') + arrow('M185 49H266V63') +
    link(['cscp'],35,64,136,106,blue,'Query 查詢端',
    label(103,84,'Query 路徑') +
    label(103,106,'18 × 32',14,500) +
    label(103,128,'3×3 · BN · ReLU',13,500) +
    label(103,150,'Fq → 576 × 64',13,500),1) +
    down(103,170,180) +
    link(['keys'],184,64,164,156,mint,'膨脹卷積及多尺度池化',
      label(266,83,'Key 路徑') +
      label(266,105,'3×3 Conv + F',13,500) +
      label(266,127,'膨脹率 1 → 2 → 4 → 8',13,500) +
      label(266,149,'融合與殘差',13,500) +
      label(266,173,'MaxPool  1² + 3² + 6²',13,500) +
      label(266,199,'46 × 64',14)) +
    rect(35,180,136,40,plain) + label(103,200,'576 個位置',14) +
    down(103,220,235) + down(266,220,235) +
    link(['scores'],35,235,313,46,violet,'QK 分數',
      label(191,248,'各自 LayerNorm → Linear') +
      label(191,269,'Q · Kᵀ  →  576 × 46',17,600,true)) +
    down(191,281,289) +
    link(['gate'],35,289,313,46,mint,'空間 softmax',
      label(191,302,'每列取 (max + mean) / 8',13,500) +
      label(191,322,'softmax　沿 576 個位置',13,500),0) +
    down(191,335,348) +
    arrow('M35 150H25V359H180') + op(191,359,'⊙') +
    label(75,347,'Fq',15,600,true) +
    down(191,370,382) +
    block('gate',35,382,313,44,blue,'Conv · BN · GELU → 對齊高寬','Conv · BN · GELU',1) +
    down(191,426,438) + arrow('M37 21H9V449H180') + op(191,449,'+') +
    arrow('M202 449H229') + label(272,449,'預測特徵',14);
  return {description:'融合特徵分兩路產生 576 個 Query 與 46 個 Key，注意力沿空間歸一化，乘回未做 LayerNorm 的卷積特徵，再還原高寬並加回原特徵。',body};
}

function correction({arrow,down,link,block}) {
  const body =
    rect(11,5,140,47,blue) +
    label(81,20,'細一層的 E') + label(81,38,'1×1 Conv',13,500) +
    rect(176,5,175,47,violet) +
    label(263,20,'AB 預測值') + label(263,38,'3×3 Conv → 插值',13,500) +
    down(81,52,72) + down(263,52,72) +
    block('pcc',11,72,340,35,plain,'Concat　64 + 64 → 128 ch','',0) +
    down(117,107,128) + down(291,107,128) +
    rect(21,128,192,43,mint) + label(117,142,'1×1 · BN · ReLU') + label(117,160,'128 → 64 ch',13,500) +
    rect(232,128,119,43,mint) + label(291,142,'1×1 · BN · ReLU',13) + label(291,160,'128 → 64 ch',13,500) +
    down(117,171,191) +
    link(['pcc'],10,191,214,152,violet,'三個雙路 RepVGG',
      label(117,209,'RepVGG × 3') +
      arrow('M117 222V227H65V240') + arrow('M117 227H169V240') +
      [20,124].map(x => rect(x,241,90,44,plain) +
        label(x+45,256,x===20?'3×3 Conv':'1×1 Conv',13) +
        label(x+45,273,'BN · ReLU',13,500)).join('') +
      arrow('M65 285V302H106') + arrow('M169 285V302H128') +
      op(117,302,'+') + label(117,328,'ReLU',13),1) +
    down(117,343,366) + arrow('M291 171V377H128') +
    label(264,264,'捷徑',13,500) + op(117,377,'+') +
    down(117,388,398) + op(117,410,'−') + down(117,421,428) + arrow('M351 28H363V410H128') +
    block('correct',149,383,196,24,mint,'減去 U 得校正斜率') +
    block('am2',11,429,340,31,plain,'校正斜率 → AM 更新');
  return {description:'較細的編碼特徵和放大的預測先拼接，再分主路和捷徑。主路經過三個雙路 RepVGG，與捷徑相加後減去對齊的預測。',body};
}

function solver({arrow,down,link,block}) {
  let body = block('fusion',15,5,340,32,mint,'初始狀態 Y₁　·　步長 h = 1/4');
  const equations = [
    ['ŷ₂ = y₁ + f₁ / 4','y₂ = y₁ + (f₁ + f̃₂) / 8'],
    ['ŷ₃ = y₂ + (3f₂ − f₁) / 8','y₃ = y₂ + (5f̃₃ + 8f₂ − f₁) / 48'],
    ['ŷ₄ = y₃ + (23f₃ − 16f₂ + 5f₁) / 48','y₄ = y₃ + (9f̃₄ + 19f₃ − 5f₂ + f₁) / 96'],
    ['y₅ = y₄ + (55f₄ − 59f₃ + 37f₂ − 9f₁) / 96']
  ];
  passes.forEach(([step,title,size],i) => {
    const y = 51+i*92;
    body += down(185,y-14,y) +
      link([step],15,y,340,78,i<3?violet:mint,'第 '+(i+1)+' 階段 '+title,
        label(88,y+16,title,16,700,true) + label(259,y+16,'輸出  '+size,13,600) +
        equations[i].map((formula,j) => label(185,y+39+j*22,formula,16,500,true)).join('') +
        (i===3?label(185,y+61,'最後一步只做預測',13,500):''));
  });
  body += label(185,426,'各項先對齊至該式左側的空間尺寸',13,500) +
    block('cscp',15,436,155,25,blue,'f　預測斜率') +
    arrow('M170 448H199') +
    block('pcc',200,436,155,25,mint,'f̃　校正斜率');
  return {description:'每個式子中的狀態和斜率均對齊輸出大小。前三步先預測再校正，最後一步僅作四階預測。',body};
}

function readout({arrow,down,link,block}) {
  const body = group(10,5,350,151) +
    block('heads',16,9,338,26,blue,'輸出頭　1×1 Conv　→　3 ch') +
    passes.map(([step,,size],i) => {
      const x=18+i*85;
      return link([step],x,41,79,72,violet,'第 '+(i+1)+' 階段輸出',
        label(x+39,57,'D'+(i+1),16,600,true) +
        layers(x+24,78,22,14,3,'#b5b6e6') +
        label(x+39,102,size.replaceAll(' ',''),13,500)) +
        down(x+39,113,129);
    }).join('') +
    label(185,141,'雙線性插值至 288 × 512　·　對齊角點',13,500) +
    down(185,156,173) +
    link(['heat'],10,173,350,100,blue,'四頭逆序拼接及投影',
      label(185,191,'Concat　·　由後往前拼接') +
      [4,3,2,1].map((d,i) => rect(35+i*76,207,72,28,mint)+
        label(71+i*76,221,'D'+d+' × 3',14,600,true)).join('') +
      label(185,253,'1×1 Conv　·　12 → 3 ch'),0) +
    down(185,273,290) +
    block('heat',10,290,350,46,mint,'逐點 sigmoid','1 × 3 × 288 × 512',1) +
    down(185,336,353) +
    link(['coords'],10,353,350,107,plain,'逐幀解碼三個位置',
      label(185,372,'分開看三張熱圖') +
      label(185,395,'分數 > 0.5　→　找外輪廓',14,500) +
      label(185,417,'取面積最大的外接矩形中心',14,500) +
      arrow('M185 427V437') +
      label(185,448,'換回原圖座標 (x, y)'));
  return {description:'四個輸出頭各產生三個通道，對齊後逆序拼接，再投影成三張熱圖。分別依最大外接框的中心找出球心。',body};
}
