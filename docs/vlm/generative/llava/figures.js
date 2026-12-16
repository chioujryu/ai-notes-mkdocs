// Hand-laid diagrams share section and operation IDs with the numerical notebook.
const ink = '#19334a', stroke = '#46647c', blue = '#e4effb', teal = '#ddf3ed',
      sand = '#f4effa', paper = '#ffffff', accent = '#b74b16';
let serial = 0;

function label(x,y,value,size=14,weight=600) {
  return `<text x="${x}" y="${y}" dy=".34em" fill="${ink}" font-size="${size}" font-weight="${weight}">${value}</text>`;
}

function panel(x,y,w,h) {
  return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="#f7fafc"
    stroke="${stroke}" stroke-dasharray="5 4"/>`;
}

function junction(x,y) {
  return `<circle cx="${x}" cy="${y}" r="2.5" fill="${ink}"/>`;
}

function drawNode({step,op,layer,x,y,w,h,name,fill,detail},active) {
  const mid = y+h/2;
  const marker = active ? `<path d="M${x+3} ${mid-5}l6 5-6 5Z" fill="${accent}"/>` : '';
  return `<a href="#${step}" data-target="${step}"${op ? ` data-op="${op}"` : ''}
    ${layer ? `data-layer="${layer}" ` : ''}aria-label="${name}${detail?'，'+detail:''}"${active?' aria-current="step"':''}>
    <rect class="outline" x="${x}" y="${y}" rx="3" width="${w}" height="${h}" fill="${fill}" stroke="${stroke}"/>
    ${marker}${label(x+w/2,mid-(detail?9:0),name)}
    ${detail ? label(x+w/2,mid+9,detail,13,500) : ''}
  </a>`;
}

function drawing(id) {
  const nodes=[];
  function block(key,cx,y,w,h,name,fill=blue,detail='') {
    const [step,op,layer] = key.split('.');
    nodes.push({step,op,layer,x:cx-w/2,y,w,h,name,fill,detail});
  }
  function arrow(d, dashed=false) {
    return `<path d="${d}" fill="none" stroke="${stroke}" stroke-width="1.35"
      stroke-linejoin="round" ${dashed?'stroke-dasharray="4 3"':''} marker-end="url(#${id}-tip)"/>`;
  }
  const down=(x,y,end)=>arrow(`M${x} ${y}V${end-1}`);
  return {block,arrow,down,nodes};
}

const diagrams = [
  {steps:['story'], title:'圖 1　LLaVA-1.5-7B 全貌', draw:overview},
  {steps:['input','patch','embed','pos'],title:'圖 2　RGB 到圖塊向量',draw:input},
  {steps:['vq','va'],title:'圖 3　視覺編碼層',layers:24,draw:attention},
  {steps:['select','proj1','proj2'],title:'圖 4　視覺投影器',draw:projector},
  {steps:['text','merge'],title:'圖 5　圖文合流',draw:fusion},
  {steps:['lq','la'],title:'圖 6　因果注意力',layers:32,draw:(d,l)=>attention(d,l,true)},
  {steps:['ffn'],title:'圖 7　SwiGLU',layers:32,draw:ffn},
  {steps:['norm','head'],title:'圖 8　讀出顏色',draw:readout},
  {steps:['cache'],title:'圖 9　KV Cache 與停止生成',draw:cache}
];

const diagram = (step,full) => (!full && diagrams.find(d=>d.steps.includes(step))) || diagrams[0];

export function caption(step,full=false,op='',layer=1) {
  const {title,layers}=diagram(step,full);
  return layers ? `${title}　${layer} / ${layers}` : title;
}

export function figure(step,full=false,op='',layer=1) {
  const id = 'llava-fig-'+(++serial);
  const context = drawing(id);
  const {body,description} = diagram(step,full).draw(context,layer);
  const {nodes}=context;
  const current = nodes.find(n=>n.step===step && n.op===op) || nodes.find(n=>n.step===step);
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 530" width="100%" id="${id}"
      text-anchor="middle" role="group" aria-labelledby="${id}-title" aria-describedby="${id}-desc">
    <title id="${id}-title">${caption(step,full,op,layer)}</title>
    <desc id="${id}-desc">${description}</desc>
    <defs>
      <marker id="${id}-tip" viewBox="0 0 8 8" refX="8" refY="4" orient="auto"
          markerUnits="userSpaceOnUse" markerWidth="7" markerHeight="7">
        <path d="M0 0L8 4 0 8Z" fill="${stroke}"/>
      </marker>
    </defs>
    <style>
      #${id}{display:block;font-family:Arial,"Microsoft JhengHei","PingFang TC",sans-serif}
      #${id} a{cursor:pointer;text-decoration:none}
      #${id} a[aria-current] .outline{stroke:${accent};stroke-width:3;fill:#ffedd2}
      #${id} a:not([aria-current]):hover .outline{stroke:#10605f;stroke-width:2.5}
      #${id} a:focus-visible .outline{stroke:${ink};stroke-width:3;stroke-dasharray:5 3}
    </style>
    ${body}${nodes.map(n=>drawNode(n,n===current)).join('')}
  </svg>`;
}

function overview({block,arrow,down}) {
  block('story',180,4,346,28,'左邊充電座亮什麼顏色？',paper);
  block('input',63,64,92,26,'RGB 圖片');
  block('patch',168,64,92,26,'切圖塊');
  block('embed',116,101,198,25,'Patch Embedding');
  block('pos',116,137,198,25,'CLS ＋ 位置嵌入 · LN',paper);
  block('vq',63,173,92,26,'Q、K、V');
  block('va',168,173,98,26,'Attn · MLP');
  block('select',116,210,198,25,'取第 23 層 · 去 CLS');
  block('proj1',61,253,108,39,'Projector',sand,'FC₁ + GELU');
  block('proj2',173,253,88,39,'FC₂',sand,'4096 維');
  block('text.tokenize',294,64,104,91,'分詞',teal,'文字與佔位');
  block('text.lookup',294,197,104,95,'詞嵌入',teal,'T × 4096');
  block('merge',180,307,346,32,'替換圖片佔位符　(L = T + 576)',teal);
  block('lq',55,379,80,34,'RoPE',teal);
  block('la',167,379,114,34,'因果注意力',teal);
  block('ffn',284,379,90,34,'SwiGLU',teal);
  block('norm',259,438,162,30,'RMSNorm',paper);
  block('head',81,438,148,30,'LM Head · 選詞',sand);
  block('cache',173,483,332,40,'生成下一個 token',paper,'沿用 K、V，遇到 EOS 就停止');
  const body=panel(7,42,218,200)+panel(232,42,124,258)+
    label(116,52,'CLIP ViT-L/14　× 24',13)+label(294,52,'文字',13)+
    down(63,32,42)+down(294,32,42)+arrow('M109 77H121')+
    down(168,90,101)+down(116,126,137)+down(63,162,173)+
    arrow('M109 186H118')+down(168,199,210)+down(61,235,253)+
    arrow('M115 272H128')+down(173,292,307)+
    down(294,155,197)+down(294,292,307)+
    panel(7,352,332,71)+label(173,365,'Vicuna-7B　Decoder × 32',14)+
    down(55,339,352)+arrow('M95 396H109')+arrow('M224 396H238')+
    down(284,413,438)+arrow('M178 453H156')+down(81,468,483)+
    arrow('M339 503H351V364H340',true);
  return {body, description:'圖片經 CLIP 和兩層投影器產生 576 列向量，替換文字序列中的圖片佔位符。Vicuna 讀完序列，再逐個產生 token，直到 EOS。'};
}

function input({block,arrow,down}) {
  block('input.rgb',84,8,148,47,'RGB 影像',paper,'448 × 672 × 3');
  block('input.pad',276,8,148,47,'上下補邊',blue,'672 × 672 × 3');
  block('input.resize',276,75,148,47,'雙三次縮放',blue,'336 × 336 × 3');
  block('input.normalize',84,75,148,47,'通道標準化',blue,'1 × 3 × 336 × 336');
  block('patch.split',84,146,148,46,'切成 24 × 24 格',blue,'每格 3 × 14 × 14');
  block('patch.flatten',276,146,148,46,'每格攤成一列',blue,'576 × 588');
  block('embed.embed',211,219,273,46,'Patch Embedding　·　無偏置',blue,'[576 × 588] · [588 × 1024]');
  block('pos.cls',180,294,296,41,'最前面插入 CLS',paper,'577 × 1024');
  block('pos.pos',180,362,296,41,'加位置向量',blue,'每個位置都有 1024 個數');
  block('pos.ln',180,430,296,33,'Pre-LayerNorm',paper);
  block('vq.ln.1',180,490,296,33,'CLIP ViT　·　第 1 層');
  const body = arrow('M158 31H201')+down(276,55,75)+arrow('M202 98H159')+
    down(84,122,146)+arrow('M158 169H201')+down(276,192,219)+
    label(38,242,'CLS',14)+arrow('M38 254V280H107V293')+
    down(211,265,294)+down(180,335,362)+down(180,403,430)+down(180,463,490);
  return {body,description:'先將橫幅圖補成正方形，再縮至 336 像素。標準化後，把每個圖塊投影成 1024 維，插入 CLS、加入位置向量並做 LayerNorm。'};
}

// Q and K go into the score matrix. The V path bypasses the score and
// normalization blocks. Only the language decoder rotates Q and K.
function attention({block,arrow,down},layer,language=false) {
  const q=language?'lq':'vq', a=language?'la':'va', color=language?teal:blue;
  const tokenShape=language?'L × 4096':'577 × 1024';
  const top=language?'Vicuna':'CLIP ViT';
  block(language?'lq.rms':'vq.ln',180,30,202,25,language?'RMSNorm':'LayerNorm',paper);
  for (const [i,name] of ['Q','K','V'].entries()) {
    block(q+'.'+name.toLowerCase(),88+92*i,75,76,25,name,color);
  }
  let body = label(180,11,`${top} 第 ${layer} 層　·　${tokenShape}`)+
    junction(180,20)+down(180,20,30)+arrow('M180 55V64H88V74')+
    arrow('M180 64H272V74')+down(180,64,75)+junction(180,64);
  if(language) {
    block('lq.rope',134,113,166,26,'RoPE　·　Q、K',teal);
    body+=label(272,126,'32 頭',13)+arrow('M272 100V112M272 139V271H218');
  } else {
    block('vq.heads',180,113,260,26,'拆成 16 頭　·　每頭 64 維',blue);
    body+=arrow('M272 139V234H218');
  }
  body+=down(88,100,113)+down(180,100,113)+down(134,139,151);
  block(a+'.score',134,151,166,25,language?'Q · Kᵀ / √128':'Q · Kᵀ / √64',color);
  if(language) {
    block('la.mask',134,188,166,25,'加因果遮罩',paper);
    body+=down(134,176,188);
  }
  const y=language?225:188;
  block(a+'.softmax',134,y,166,25,'Softmax → A',paper);
  block(a+'.context',134,y+34,166,25,'A · V',color);
  block(a+'.out',180,y+70,258,25,'合併各頭　·　輸出投影',color);
  block(a+'.res1',180,y+106,170,25,'＋　加回輸入',paper);
  body+=down(134,y-12,y)+down(134,y+25,y+34)+down(134,y+59,y+70)+
    down(180,y+95,y+106)+arrow(`M180 20H21V${y+118}H94`)+label(287,163,'V',14)+
    down(180,y+131,y+146)+junction(180,y+136);
  if (language) {
    block('ffn',180,371,232,51,'前饋網路',teal,'RMSNorm → SwiGLU → 投影');
    block('ffn.res2',180,444,170,31,'＋　第二條殘差',paper);
    body+=down(180,422,444)+arrow('M180 361H339V459H266')+
      down(180,475,497)+label(180,511,'L × 4096',14);
  } else {
    block('va.ln2',180,334,170,25,'LayerNorm',paper);
    block('va.fc1',180,370,224,25,'FC₁　1024 → 4096',blue);
    block('va.quickgelu',180,406,170,25,'QuickGELU',sand);
    block('va.fc2',180,442,224,25,'FC₂　4096 → 1024',blue);
    block('va.res2',180,478,170,25,'＋　加回殘差',paper);
    for(const y of [359,395,431,467])body+=down(180,y,y+11);
    body+=arrow('M180 324H339V490H266')+label(180,518,'577 × 1024');
  }
  return {body,description:language
    ?'文字層先做 RMSNorm，再旋轉 Q 和 K。因果遮罩阻止每一列讀取未來位置，注意力和前饋網路分別接一條殘差。'
    :'每頭用 Q 和 K 算出雙向注意力，將 V 加權後合併投影。注意力和 QuickGELU 前饋網路各有一條殘差。'};
}

function projector({block,down,arrow}) {
  block('select.select',180,7,324,46,'CLIP ViT-L/14　·　取第 23 層',blue,'hidden_states[−2]　577 × 1024');
  block('select.drop',120,93,210,44,'只保留圖塊',blue,'576 × 1024');
  block('proj1.fc1',180,201,262,49,'第一層　Z · W₁ + b₁',sand,'1024 → 4096');
  block('proj1.gelu',180,275,262,37,'GELU',paper);
  block('proj2.fc2',180,337,262,49,'第二層　G · W₂ + b₂',sand,'4096 → 4096');
  block('merge',180,464,324,50,'替換圖片佔位符',teal,'與文字共用 4096 維');
  const body = arrow('M180 53V71H120V92')+arrow('M180 71H292V94',true)+
    junction(180,71)+label(292,105,'CLS',14)+label(292,126,'移除',13,500)+
    panel(17,166,326,242)+label(180,184,'MLP Projector',15)+
    down(120,137,166)+down(180,250,275)+down(180,312,337)+
    down(180,386,464)+label(275,434,'576 × 4096');
  return {body,description:'從視覺塔的 24 層中取第 23 層，移除 CLS，送入帶 GELU 的兩層投影器。每列從 1024 維變成 4096 維，圖塊數不變。'};
}

function fusion({block,down,arrow}) {
  block('proj2',87,8,152,51,'視覺投影器',sand,'576 × 4096');
  block('text.tokenize',269,8,160,51,'標記圖片位置',teal,'T 個文字 ID 與 −200');
  block('text.lookup',269,131,160,49,'文字查表',teal,'T × 4096');
  block('merge.merge',180,241,336,48,'在 −200 的位置插入圖塊向量',paper,'保留前段文字與後段問題');
  block('lq',180,463,312,55,'Vicuna　·　Decoder × 32',teal,'每列都有自己的位置編號');
  const body=down(269,59,131)+label(215,95,'跳過 −200',13,500)+
    label(87,111,'576 列',14)+label(87,134,'視覺向量',14)+
    arrow('M87 59V87M87 157V240')+down(269,180,241)+
    down(180,289,320)+panel(12,321,336,113)+
    label(180,339,'L = T + 576　·　L × 4096')+
    slots(31,357,3,teal)+slots(110,357,6,sand)+slots(255,357,3,teal)+
    label(63,412,'前文',13)+label(180,412,'視覺 × 576',13)+label(288,412,'問題等',13)+
    down(180,434,463);
  return {body,description:'文字 ID 查詞嵌入表時略過 −200，將 576 列投影後的圖塊向量插在前文和後文中間。圖中方條只示意先後順序。'};
}

function slots(x,y,count,color) {
  return Array.from({length:count},(_,i)=>(
    i===Math.floor(count/2)?label(x+i*23+9,y+17,'⋯'):
    `<rect x="${x+i*23}" y="${y}" width="18" height="35" fill="${color}" stroke="${stroke}"/>`
  )).join('');
}

function ffn({block,arrow,down},layer) {
  block('la.res1',180,8,312,33,'注意力投影 ＋ 第一條殘差',teal);
  block('ffn.rms2',180,74,198,34,'RMSNorm',paper);
  block('ffn.gate',93,150,132,47,'Gate 投影',teal,'4096 → 11008');
  block('ffn.up',246,150,132,47,'Up 投影',teal,'4096 → 11008');
  block('ffn.silu',93,229,132,36,'SiLU',sand);
  block('ffn.mul',180,302,218,46,'⊙　逐項相乘',paper,'L × 11008');
  block('ffn.down',180,377,218,46,'Down 投影',teal,'11008 → 4096');
  block('ffn.res2',180,452,198,34,'＋　加回第二條殘差',paper);
  const body=label(97,57,`第 ${layer} 層`,13)+down(180,41,74)+junction(180,56)+
    arrow('M180 56H340V469H280')+arrow('M180 108V129H93V149')+
    junction(180,129)+arrow('M180 129H246V149')+down(93,197,229)+
    down(93,265,302)+down(246,197,302)+down(180,348,377)+down(180,423,452)+
    down(180,486,500)+label(180,515,layer===32?'送到最終 RMSNorm':'L × 4096　送到下一層');
  return {description:'在每個位置，RMSNorm 的輸出分別送進 Gate 和 Up 投影。只有 Gate 分支經過 SiLU。逐項相乘後壓回 4096 維，加回原輸入。',body};
}

function readout({block,down}) {
  block('ffn.res2.32',180,7,296,40,'第 32 層的輸出',teal,'L × 4096');
  block('norm.norm',180,69,296,46,'最終 RMSNorm',paper,'L × 4096');
  block('head.last',180,137,296,46,'取最後一列',teal,'1 × 4096');
  block('head.logits',180,205,296,46,'LM Head　·　乘上詞表權重',sand,'[1 × 4096] · [4096 × 32000]');
  block('head.softmax',180,273,296,46,'Softmax　·　全部詞一起算',sand,'1 × 32000');
  block('head.argmax',180,341,296,46,'Argmax　·　選最高機率',paper,'一個 token ID');
  block('cache',180,466,296,54,'把選出的詞送回模型',teal,'第二輪只增加一列');
  const body=[47,115,183,251,319].map(y=>down(180,y,y+22)).join('')+
    down(180,387,466)+label(97,425,'red　2654')+label(267,425,'green　7933');
  return {description:'最後一列的特徵經獨立的輸出權重投影到完整詞表，從三萬兩千個機率中取最大值，再回送所選 token。',body};
}

function cache({block,arrow,down}) {
  block('cache.token',180,6,292,46,'新 token 查表　·　位置 L',teal,'1 × 4096');
  block('cache.kv',98,109,156,51,'第一輪存下的 K、V',blue,'各 32 × L × 128');
  block('cache.project',260,109,150,51,'新詞 RMSNorm',teal,'投影與 RoPE');
  block('cache.append',180,219,318,49,'舊 K、V 各接一列新值',blue,'各 32 × (L + 1) × 128');
  block('cache.attention',180,294,288,47,'新 Q 讀取全部 K、V',teal,'注意力 32 × 1 × (L + 1)');
  block('cache.decode',180,365,318,43,'注意力輸出與前饋網路',teal,'兩條殘差　·　1 × 4096');
  block('cache.eos',180,453,318,67,'RMSNorm → LM Head → 選詞',sand,'EOS　·　ID 2　停止');
  const body =panel(9,77,342,345)+label(107,93,'Decoder　× 32 層',14)+
    arrow('M180 52V65H251V108')+
    arrow('M251 160V218')+label(197,188,'新 K、V',13)+
    junction(251,171)+arrow('M251 171H345V317H325')+
    label(303,187,'新 Q',13)+down(98,160,219)+down(180,268,294)+
    down(180,341,365)+down(180,408,453);
  return {body,description:'第二輪對每層只計算新位置。新 Q、K 帶位置旋轉，新的 K、V 加到該層的快取末尾。新 Q 從全部位置讀取資訊，最後選出 EOS。'};
}
