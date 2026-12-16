import {productPreview} from '../../../javascripts/lesson-math.js';

export const escapeText=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;')
  .replaceAll('>','&gt;').replaceAll('"','&quot;');

export function format(n,digits) {
  if(Math.abs(n)<1e-14)return '0';
  if(Number.isInteger(n))return String(n);
  if(Math.abs(n)<10**(-digits))return n.toExponential(2);
  return n.toFixed(digits);
}

// Every edge is derived from its destination. Long edges bypass intermediate
// layers in separate lanes, while side inputs enter from the left.
export function diagram(steps) {
  const left=101, right=302, gap=66, mid=i=>26+gap*i;
  const arrows=[], nodes=[];
  const arrow=d=>arrows.push(`<path d="${d}" marker-end="url(#tip)"/>`);
  let lane=0;
  for(const [i,{id,block,shape,side,from}] of steps.entries()){
    const y=mid(i);
    const sources=from ? from.split(/\s+/) : i ? [steps[i-1].id] : [];
    let bypass=0;
    for(const key of sources){
      const j=steps.findIndex(step=>step.id===key);
      if(j<0 || j>=i)throw Error('無法連接 '+key+' → '+id);
      if(j===i-1) arrow(`M202 ${mid(j)+23}V${y-24}`);
      else {
        const x=317+lane++*9;
        arrow(`M${right} ${mid(j)+7}H${x}V${y-9+bypass++*10}H${right+1}`);
      }
    }
    if(side){
      nodes.push(`<g class="aux"><rect x="3" y="${y-15}" width="81" height="30" rx="2"/>
        <text x="43" y="${y+4}">${escapeText(side)}</text></g>`);
      arrow(`M84 ${y}H${left-1}`);
    }
    nodes.push(`<a href="#${id}" aria-label="第 ${i+1} 步　${escapeText(block)}" class="layer">
      <rect class="box" x="${left}" y="${y-23}" width="${right-left}" height="46" rx="2"/>
      <path class="marker" d="M107 ${y-5}l7 5-7 5Z"/>
      <text x="202" y="${y-3}">${escapeText(block)}</text>
      <text class="shape" x="202" y="${y+14}">${escapeText(shape)}</text></a>`);
  }
  return `<svg viewBox="0 0 ${Math.max(348,320+lane*9)} ${mid(steps.length-1)+52}" role="group" aria-labelledby="figTitle" text-anchor="middle">
    <title id="figTitle">前向傳播架構圖，選取方塊可跳到該步驟</title>
    <defs><marker id="tip" viewBox="0 0 8 8" refX="7.5" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L8 4 0 8Z" fill="#354e66"/></marker></defs>
    <g fill="none" stroke="#354e66" stroke-width="1.35" stroke-linejoin="round">${arrows.join('')}</g>
    ${nodes.join('')}
    <text class="figure-note" x="174" y="${mid(steps.length-1)+46}">圖 1　前向傳播與各步輸出尺寸</text>
    </svg>`;
}

function operand([label,x,shape],digits){
  const scalar=typeof x==='number';
  const data=scalar?[[x]]:x;
  const dims=shape??(scalar?'':data.length+'×'+data[0].length);
  const cells=data.map(row=>row.map(v=>typeof v==='string'?v:format(v,digits)));
  const widths=cells[0].map((_,i)=>Math.max(...cells.map(r=>r[i].length)));
  const values=cells.map(row=>row.map((v,i)=>v.padStart(widths[i])).join('  ')).join('\n');
  return `<span class="operand"><span class="symbol">${escapeText(label)} <small>[${escapeText(dims)}]</small></span>
    <span class="values${scalar?' scalar':''}">${escapeText(values)}</span></span>`;
}

function expression(items,digits){
  return '<div class="expr">'+items.map(item=>Array.isArray(item)?operand(item,digits):
    item==='↵'?'</div><div class="expr">':'<span class="op">'+escapeText(item)+'</span>').join('')+'</div>';
}

function expandedProduct(line) {
  if(line.preview)return line.preview.items;
  if(!line.unitWidth)return productPreview(line);
  // productPreview divides each row of B by its repetition count. Share
  // that factor between operands so both embeddings keep unit length.
  const items=line.items.slice();
  const k=items[0][1][0].length;
  const factor=j=>Math.sqrt(Math.ceil((line.unitWidth-j)/k));
  items[0]=['A',items[0][1].map(row=>row.map((v,j)=>v/factor(j)))];
  items[2]=['B',items[2][1].map((row,j)=>row.map(v=>v*factor(j)))];
  return productPreview({...line,items});
}

export function equation(line,digits) {
  const {title,real,rule,items}=line;
  const preview=expandedProduct(line);
  const method=line.preview?.note??(line.unitWidth?
    '兩側的特徵用相同規則循環填滿。每個元素若出現 k 次，每份就除以 √k，這樣長度和內積都不變。':
    '把 A 的欄重複到指定寬度，把 B 對應的每列平分給各份，其餘方向循環補滿。');
  const large=preview?`<details data-preview><summary>看實際尺寸的乘法</summary>
    <p>這是單步尺寸練習。${method}每個顯示值都算過完整內積，省略號只收起中間的列與欄。這組數字用來核對乘法，下一步仍沿用完整小例。</p>
    ${expression(preview,digits)}</details>`:'';
  return `<div class="calculation"><h3>${escapeText(title)}</h3>
    <p class="dimensions">實務尺寸　${escapeText(real)}</p>
    <p>${escapeText(rule)}</p>${expression(items,digits)}${large}</div>`;
}
