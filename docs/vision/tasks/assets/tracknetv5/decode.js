import {map as each, recorder, tr, sum} from '../../../../javascripts/lesson-math.js';

const image = '288×512';
const around = [[1,0],[1,1],[0,1],[-1,1],[-1,0],[-1,-1],[0,-1],[1,-1]];

// The first pixel of each 8-connected group is on its outer boundary.
function regions(mask) {
  const left = mask.map(row=>row.slice()), groups = [];
  mask.forEach((row,y)=>row.forEach((_,x)=>{
    if (!left[y][x]) return;
    const group = [[x,y]];
    left[y][x] = 0;
    for (const [u,v] of group) {
      for (const [dx,dy] of around) {
        if (!left[v+dy]?.[u+dx]) continue;
        left[v+dy][u+dx] = 0;
        group.push([u+dx,v+dy]);
      }
    }
    groups.push(group);
  }));
  return groups;
}

function boxCenter(groups, log) {
  const boxes = groups.map(group=>{
    const xs = group.map(([x])=>x), ys = group.map(([,y])=>y);
    const x = Math.min(...xs), y = Math.min(...ys);
    const w = Math.max(...xs)-x+1, h = Math.max(...ys)-y+1;
    return [x,y,w,h,w*h];
  });
  const [x,y,w,h] = boxes.reduce((a,b)=>a[4]>b[4]?a:b);
  const center = [x+w/2,y+h/2], point = center.map(Math.trunc);
  log('NYCU · 取最大外接框的中心', image+' → 1×2',
    '左上角是 (0, 0)，x 向右，y 向下。相鄰或斜角相接的亮格算一組。每列列出一組的左上角、寬、高和面積。寬高都包含頭尾兩格，選面積最大的框，左上角加半個寬高後捨去小數。',
    ['x、y、寬、高、面積',boxes],'↵',['左上角',[[x,y]]],'+',['寬、高',[[w,h]]],'÷ 2 =',
    ['中心',[center]],'→',['球心 x、y',[point]]);
  return point;
}

// Follow pixel centres clockwise. A thin branch may revisit a pixel, so
// stop only when the first directed edge repeats.
function outline(mask, [x0,y0]) {
  let x=x0, y=y0, start=5, first;
  const vertices = [];
  while (true) {
    let step = 0;
    for (;step<8;step++) {
      const [dx,dy] = around[(start+step)%8];
      if (mask[y+dy]?.[x+dx]) break;
    }
    if (step===8) return [[x,y]];
    const direction = (start+step)%8;
    if (x===x0 && y===y0 && direction===first) return vertices;
    first ??= direction;
    vertices.push([x,y]);
    const [dx,dy] = around[direction];
    x += dx;
    y += dy;
    start = (direction+5)%8;
  }
}

function moments(vertices) {
  const edges = vertices.map((point,i)=>[...point,...vertices[(i+1)%vertices.length]]);
  const terms = edges.map(([x,y,u,v])=>{
    const k = x*v-y*u;
    return [k,(x+u)*k,(y+v)*k];
  });
  const totals = tr(terms).map(sum);
  return {edges,terms,totals,m00:totals[0]/2,m10:totals[1]/6,m01:totals[2]/6};
}

function contourCenter(mask, groups, log) {
  const contours = groups.map(group=>moments(outline(mask,group[0])));
  const best = contours.reduce((a,b)=>a.m00>b.m00?a:b);
  const {edges,terms,totals,m00,m10,m01} = best;
  log('Tang · 沿最大外輪廓逐邊計算', image+' → N×2',
    '左上角是 (0, 0)，x 向右，y 向下。沿亮區外緣的格子中心繞一圈，選包圍面積最大的輪廓。每列是一條邊，前兩欄是起點 (x, y)，後兩欄是終點 (u, v)。先算 k = x × v − y × u，再算兩個方向的加權值。',
    ['各輪廓面積',contours.map(c=>[c.m00])],'↵',['各邊起點與終點',edges],'→',
    ['k、(x+u)k、(y+v)k',terms],'→',['各欄總和',[totals]]);
  if (!m00) {
    log('Tang · 這一幀無法求質心','N×2 → 0×2',
      '最大輪廓的面積為 0，不能用它當除數。單點或直線都可能出現這種情況，本幀沒有球心座標。',
      ['k 的總和',[[totals[0]]]],'÷ 2 =',['m00',[[m00]]]);
    return null;
  }
  const center = [m10/m00,m01/m00], point = center.map(Math.trunc);
  log('Tang · 用面積和一階矩求質心', 'N×2 → 1×2',
    '三欄總和分別除以 2、6、6，得到包圍面積 m00 和兩個方向的一階矩 m10、m01。將兩個矩各除以面積，得到輪廓內部的質心，再捨去小數。',
    ['各欄總和',[totals]],'÷',['各欄除數',[[2,6,6]]],'=',['m00、m10、m01',[[m00,m10,m01]]],'↵',
    ['m10、m01',[[m10,m01]]],'÷',['m00',[[m00]]],'=',['質心',[center]],'→',['球心 x、y',[point]]);
  return point;
}

export function decode(map, version) {
  const book = {}, log = recorder(book, 'lines');
  const nycu = version === 'a';
  const mask = nycu
    ? log('NYCU · 找出亮區', image+' → '+image,
      '只留下機率嚴格大於 0.5 的格子。剛好等於 0.5 也記為 0。',
      ['機率',map],'>',['門檻',[[.5]]],'→',['遮罩',each(map,p=>Number(p>.5))])
    : quantize(map, log);
  const groups = regions(mask);
  let point = null;
  if (!groups.length) {
    log('本幀未偵測到球', image+' → 0×2',
      '沒有任何格子通過門檻，因此本幀沒有球心座標。',['遮罩',mask],'→',['前景格數',[[0]]]);
  } else if (nycu) {
    point = boxCenter(groups,log);
  } else {
    point = contourCenter(mask,groups,log);
  }
  return {point, mask, lines:book.lines};
}

function quantize(map, log) {
  const bytes = each(map,p=>Math.trunc(p*255));
  return log('Tang · 轉成灰階整數再篩選', image+' → '+image,
    '機率與門檻都乘 255 再捨去小數。0.5 變成 127，灰階值至少為 128 才留下。遮罩用 1 代表前景。',
    ['機率',map],'× 255 =',['放大',each(map,p=>p*255)],'→',['取整',bytes],'↵',
    ['取整',bytes],'>',['門檻',[[127]]],'→',['遮罩',each(bytes,v=>Number(v>127))]);
}
