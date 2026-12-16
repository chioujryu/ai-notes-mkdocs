// Small views on the same recorded forward pass as the workbook.
const el = id => document.getElementById(id);
const esc = value => String(value).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');

function table(headings,rows) {
  return '<div class="scroll" tabindex="0"><table><thead><tr>'+
    headings.map(x=>'<th scope="col">'+esc(x)+'</th>').join('')+
    '</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(v=>'<td>'+esc(v)+'</td>').join('')+'</tr>').join('')+
    '</tbody></table></div>';
}

function smallMatrix(name,rows,fmt) {
  return '<div class="matrix"><b>'+name+' <span>['+rows.length+'×'+rows[0].length+']</span></b>'+
    '<div class="values"><table><tbody>'+rows.map(row=>'<tr>'+row.map(v=>'<td>'+fmt(v)+'</td>').join('')+
    '</tr>').join('')+'</tbody></table></div></div>';
}

function example(chapters,fmt) {
  const [x,,w,,y] = chapters.embed[0][0].lines[0];
  const values = matrix=>matrix.v.map(row=>row.filter(Number.isFinite)).filter(row=>row.length);
  const operand = (name,matrix)=>smallMatrix(name,values(matrix),fmt);
  return '<div class="equation">'+operand('中心 RGB',x)+'<span class="op">·</span>'+
    operand('有效權重',w)+'<span class="op">=</span>'+operand('兩塊的輸出',y)+'</div>';
}

function distribution(round,fmt) {
  const rows = ['red','green','</s>'].map((label,i)=>[label,[2654,7933,2][i],fmt(round.logits[i]),fmt(round.p[i])]);
  rows.push(['其餘 31,997 詞合計','—','各為 0',fmt(1-round.p.reduce((a,v)=>a+v,0))]);
  return table(['詞','ID','分數','機率'],rows);
}

function weights(f,layer,fmt) {
  const labels=['左燈 329','右燈 340','left 620','冒號 636'];
  return '<b>第 '+layer+' 層　·　列 636 正在讀誰？</b>'+f.attention[layer-1].map((p,i)=>
    '<div class="bar"><span>'+labels[i]+'</span><div><i style="width:'+(p*100)+'%"></i></div><output>'+
    fmt(p)+'</output></div>').join('');
}

export function visuals({chapters,facts:f}, variant, digits, layers) {
  const fmt = x => {
    if (Number.isInteger(x)) return String(x);
    const text=x.toFixed(digits);
    return Number(text)===0||Math.abs(x)<1&&Math.abs(Number(text))===1 ? x.toExponential(digits) : text;
  };
  const a = variant==='A';
  el('photo').src='./'+variant+'.png';
  el('photo').alt='左邊 01 號充電座亮'+(a?'紅':'綠')+'燈，右邊 02 號亮'+(a?'綠':'紅')+'燈';
  el('square').src='./'+variant+'-336.png';
  el('which').textContent='圖 '+variant+'　·　'+(a?'左紅，右綠':'左綠，右紅');
  const red = f.rgb[0][0];
  el('pixel-eq').textContent='左燈的 R 通道　('+red+' ÷ 255 − 0.48145466) ÷ 0.26862954 ≈ '+
    fmt((red/255-.48145466)/.26862954);
  el('mini').innerHTML=example(chapters,fmt);
  el('projected').innerHTML=table(['圖塊','第 0 欄 · 顏色','第 1 欄 · 位置'],
    f.projected.map((r,i)=>[i?'右燈 305':'左燈 294',...r.map(fmt)]));
  el('prompt').textContent=f.prompt;
  if(!el('tokens').children.length){
    el('tokens').innerHTML=table(['原始位置','分詞','ID','合流位置'],
      f.ids.map((id,i)=>[i,f.pieces[i],id,id===-200?'35～610':i>f.start?i+575:i]));
  }
  el('weights').innerHTML=weights(f,layers.la,fmt);
  el('first-result').innerHTML=distribution(f.rounds[0],fmt);
  el('second-result').innerHTML=distribution(f.rounds[1],fmt);
  el('answer').textContent='圖 '+variant+'　第一輪選出 '+f.word+'（ID '+f.rounds[0].token+'）';
  el('chosen').textContent=f.word;
  el('stop').textContent='第二輪選出 '+f.stop+'，回答結束。你看到的答案是 '+f.word+'。';
  el('difference').textContent=f.maxError.toExponential(digits);
}
