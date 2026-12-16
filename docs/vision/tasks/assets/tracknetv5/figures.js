// All links lead to real lesson sections. Node coordinates refer to their centre.
const label=(x,y,t,cls='')=>`<text x="${x}" y="${y}" class="${cls}">${t}</text>`;
const wire=(d,style='')=>`<path class="wire ${style}" marker-end="url(#arrow)" d="${d}"/>`;
function node(id,x,y,w,title,size,color='blue',line) {
  return {id,x,y,w,title,size,color,line};
}

function block({id,x,y,w,title,size,color,line},active) {
  const h=size?50:36, left=x-w/2, top=y-h/2;
  const offset=line===undefined?'':` data-line="${line}"`;
  return `<a href="#${id}"${offset} class="block ${color}"${active?' aria-current="step"':''}>
    <title>${title} ${size||''}</title>
    <g transform="translate(${left} ${top})">
      <path class="top" d="M0 0 l7 -6 h${w} l-7 6Z"/>
      <path class="side" d="M${w} 0 l7 -6 v${h} l-7 6Z"/>
      <rect width="${w}" height="${h}"/>
      ${label(w/2,size?20:23,title,'name')}
      ${size?label(w/2,40,size,'size'):''}
    </g>
  </a>`;
}

function overview() {
  return {
    title:'圖 1　同一段影片，兩條追球路線',height:525,
    nodes:[
      node('story',236,32,225,'球場上的五幀','1280 × 720 · 30 fps','ink'),
      node('input',236,119,225,'取樣與縮放','512 × 288','ink'),
      node('a-input',113,221,183,'Chang · 5 幀','RGB + 背景差'),
      node('b-input',356,221,183,'Tang · 3 幀','中間三幀 RGB','mint'),
      node('a-gate',113,308,183,'Motion Prompt','R(2+1)D + SCG'),
      node('b-mdd',356,308,183,'MDD','U-Net + R-STR','mint'),
      node('result',236,404,228,'熱圖 → 球心','外接矩形 / 輪廓質心','ink'),
      node('compare',236,488,228,'比較兩版的判斷','','ink')
    ],
    paths:['M236 58V84','M236 145V166H113V186','M236 145V166H356V186','M113 247V273','M356 247V273','M113 334V352H236V369','M356 334V352H236V369','M236 430V460'],
    extra:''
  };
}

function nycu() {
  return {
    title:'圖 2　Chang 等人 · 五幀網路',height:550,
    nodes:[
      node('a-input',228,37,216,'五幀輸入','5 × 4 × 288 × 512','ink'),
      node('a-r21',108,134,162,'R(2+1)D','20 × 288 × 512'),
      node('a-motion',341,134,172,'時間差分 D','1 × 288 × 512','mint'),
      node('a-gate',341,216,172,'Motion Prompt','門控 + MaxPool','mint'),
      node('a-encoder',108,298,162,'Encoder 1','128 × 288 × 512','blue',0),
      node('a-encoder',108,379,162,'Encoder 2','128 × 144 × 256','blue',7),
      node('a-encoder',108,460,162,'Encoder 3','128 × 72 × 128','blue',14),
      node('a-bottle',226,522,185,'Bottleneck · 256','','ink'),
      node('a-decode1',341,460,172,'MBConv + SCG 1','128 × 72 × 128','purple'),
      node('a-decode2',341,379,172,'MBConv + SCG 2','128 × 144 × 256','purple'),
      node('a-decode3',341,298,172,'MBConv + SCG 3','128 × 288 × 512','purple'),
      node('a-head',108,216,162,'1 × 1 + Sigmoid','5 × 288 × 512','ink')
    ],
    paths:['M228 63V80H108V99','M228 63V80H341V99','M341 160V181',
      'M108 160V174H10V298H23','M108 324V344','M108 405V425','M108 486V522H129',
      'M326 522H341V490','M341 435V410','M341 354V329','M256 298H246V216H200'],
    extra:[298,379,460].map((y,i)=>wire(`M189 ${y+9}H250`,'skip-wire')+
      label(221,y-1,'x'+['₁','₂','₃'][i],'small')+
      wire(`M428 216H465V${y}H439`,'hint')+label(448,y-9,'M'+['₃','₂','₁'][i],'small')).join('')+
      label(106,263,'跳接傳回細節','small')
  };
}

function tang() {
  const layers=[1,2,3,4].map((n,i)=>node('b-attn'+n,65+i*114,398,88,'第 '+n+' 層','2 heads','purple'));
  return {
    title:'圖 3　Tang 等人 · 三幀網路',height:537,
    nodes:[
      node('b-input',113,42,184,'三幀 RGB','9 × 288 × 512','ink'),
      node('b-mdd',355,42,172,'MDD','4 × 288 × 512','mint'),
      node('b-encoder',113,147,184,'U-Net Encoder','64 → 128 → 256 → 512'),
      node('b-decoder',355,147,172,'Decoder','256 → 128 → 64'),
      node('b-draft',355,247,172,'熱圖草稿 Z′','3 × 288 × 512','mint'),
      node('b-patch',113,247,184,'Patch + Position','1728 × 256','purple'),
      ...layers,
      node('b-head',245,495,335,'PixelShuffle + 殘差 + Sigmoid','3 × 288 × 512','ink')
    ],
    paths:['M205 42H263','M355 68V87H113V112','M113 68V112','M205 154H264',
    'M355 173V212','M441 42H466V247H452','M269 247H216','M113 273V304H65V363',
    'M109 398H130','M223 398H244','M337 398H358','M407 424V460','M355 273V296H463V495H423'],
    extra:label(229,107,'13 channels','small')+label(239,143,'skip','small')+
    label(235,236,'Z′','small')+label(313,318,'Transformer Encoder','name')+
    label(313,339,'每頭 d = 128','size')+label(445,478,'Z′','small')+label(408,194,'1 × 1','small')
  };
}

// Number in a detail node points to its first equation in the workbook.
function zoom(id,index){
  const module=(line,x,y,title,dim,color='blue',w=185)=>node(id,x,y,w,title,dim,color,line);
  const frame=Math.floor(Math.max(0,index-1)/2);
  if(id==='a-gate') return {
    title:'圖 2a　門控殘差運動提示',height:526,
    nodes:[node('a-motion',236,38,176,'原始差分 D','1 × 288 × 512','ink'),
      module(0,120,138,'AvgPool','3 × 3'),module(1,120,231,'卷積 G','3 × 3'),
      module(2,120,321,'閘門 g','σ(G / τ)','mint'),
      module(3,354,231,'轉換 T(D)','Depthwise 3 × 3','mint'),
      module(4,236,410,'(1 − g) ⊙ D + g ⊙ T(D)','1 × 288 × 512','purple',263),
      module(5,236,493,'運動提示 M','Sigmoid → MaxPool','ink')],
    paths:['M236 64V84H120V103','M236 64V84H354V196','M120 164V196','M120 257V286',
      'M120 347V376','M354 257V376','M236 64V376','M236 436V458'],
    extra:label(260,348,'D','small')
  };
  if(id==='a-r21')return {
    title:'圖 2b　R(2+1)D · 分開看空間和時間',height:514,
    nodes:[module(0,236,44,'換軸','C × T × H × W','ink'),
      module(1,236,145,'空間卷積','1 × 3 × 3','blue'),
      module(6,236,224,'BN + SiLU','','mint'),
      module(7,236,303,'時間卷積','3 × 1 × 1','blue'),
      module(8,236,382,'BN + SiLU','','mint'),
      module(9,236,467,'攤平 T 和 C','20 × 288 × 512','ink')],
    paths:['M236 70V110','M236 171V196','M236 243V268','M236 329V354','M236 401V432'],
    extra:label(399,149,'單幀鄰格','small')+label(399,307,'相鄰三幀','small')
  };
  if(id.startsWith('a-decode'))return {
    title:'圖 2c　解碼 '+id.at(-1)+' · 空間與通道閘門',height:534,
    nodes:[module(0,236,36,'放大 × 2 + 跳接','Concat → Conv','ink',214),
      module(3,236,123,'MBConv → V','1×1 / DW / 1×1'),
      module(9,120,222,'通道閘 · GAP','[V, M] → 129','mint'),
      module(10,120,310,'MLP → σ','129 → 64 → 128','mint'),
      module(12,352,266,'空間閘 · Conv','mean(V) → σ','mint'),
      module(13,222,401,'V ⊙ gₛ ⊙ g꜀','雙閘調節','purple'),
      module(14,112,491,'DW → 1×1','混合特徵'),
      module(15,353,491,'殘差相加','V + 混合特徵','ink')],
    paths:['M236 62V88','M236 149V164H120V187','M236 149V164H352V231',
      'M120 248V275','M120 336V353H165V366','M352 292V353H286V366','M236 149V366',
      'M222 427V443H112V456','M205 491H255','M330 123H466V438H353V456'],
    extra:label(421,112,'V','small')+label(100,381,'g꜀','small')+label(344,381,'gₛ','small')
  };
  if(id==='b-mdd')return {
    title:'圖 3a　MDD · 分開保留亮暗變化',height:504,
    nodes:[module(0,234,45,'映射參數 k、m','共用 a、b','ink'),
      ...[0,1].flatMap((i)=>[module(1+3*i,119+i*234,156,i?'後幀 − 中幀':'中幀 − 前幀','Δ'+(i?'₂₃':'₁₂')),
      module(2+3*i,65+i*234,278,'變亮','A(Δ⁺)','mint',90),module(3+3*i,173+i*234,278,'變暗','A(Δ⁻)','purple',90)]),
      module(7,235,411,'與三幀 RGB 交錯拼接','3 + 2 + 3 + 2 + 3','ink',259)],
    paths:['M119 182V205H65V243','M119 182V205H173V243','M353 182V205H299V243',
      'M353 182V205H407V243',...[65,173,299,407].map(x=>`M${x} 304V339H235V376`)],
    extra:label(235,103,'先算兩段亮度差，再套用映射','small')+label(235,473,'13 × 288 × 512','name')
  };
  if(id.startsWith('b-attn'))return {
    title:'圖 3b　Transformer 第 '+id.at(-1)+' 層',height:545,
    nodes:[module(0,226,41,'Q、K、V 投影','1728 × 256','ink'),
      module(3,115,149,'Head 1','Q · Kᵀ / √128','blue',165),module(8,324,149,'Head 2','Q · Kᵀ / √128','blue',165),
      module(5,115,237,'Softmax · V','1728 × 128','mint',165),module(10,324,237,'Softmax · V','1728 × 128','mint',165),
      module(13,226,325,'Concat → Wₒ','','purple'),
      module(14,226,384,'Add & Norm','','ink'),
      module(16,226,448,'FFN · ReLU','256 → 1024 → 256'),
      module(18,226,518,'Add & Norm','','ink')],
    paths:['M226 67V92H115V114','M226 67V92H324V114','M115 175V202','M324 175V202',
      'M115 263V281H226V297','M324 263V281H226V297','M226 344V356','M226 403V414','M226 474V490',
      'M326 41H454V384H331','M134 384H65V518H128'],
    extra:label(390,373,'殘差','small')+label(94,501,'殘差','small')
  };
  if(id==='b-head')return {
    title:'圖 3c　R-STR · 修正熱圖',height:500,
    nodes:[node('b-draft',233,42,192,'門控草稿 Z′','3 × 288 × 512','ink'),
      node('b-patch',146,150,192,'Patch + Position','1728 × 256','purple'),
      node('b-attn1',146,242,192,'Transformer × 4','1728 × 256','purple'),
      module(0,146,333,'1×1 投影','256 × 18 × 32'),
      module(1+2*frame,146,434,'PixelShuffle','第 '+(frame+1)+' 幀 · 288 × 512','mint'),
      module(2+2*frame,359,434,'σ(Z′ + Δ)','3 × 288 × 512','ink',178)],
    paths:['M233 68V84H146V115','M146 176V207','M146 268V298','M146 359V399','M242 434H265','M329 42H359V399'],
    extra:label(378,297,'Z′','small')+label(257,421,'Δ','small')
  };
}

export function figure(id,index=0,detail=false) {
  const expanded=zoom(id,index);
  const chart=(detail&&expanded)||(id.startsWith('a-')?nycu():id.startsWith('b-')?tang():overview());
  const nodes=chart.nodes.filter(n=>n.id===id);
  const current=nodes.filter(n=>n.line===undefined||n.line<=index)
    .sort((a,b)=>a.line-b.line).at(-1)||nodes[0];
  const svg=`<svg viewBox="0 0 480 ${chart.height}" role="group" aria-label="${chart.title}">
    <defs><marker id="arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L8 4L0 8Z" fill="#49637a"/></marker></defs>
    ${chart.paths.map(x=>wire(x)).join('')}${chart.extra||''}
    ${chart.nodes.map(n=>block(n,n===current)).join('')}
  </svg>`;
  return {svg,caption:chart.title,hasDetail:!!expanded};
}
