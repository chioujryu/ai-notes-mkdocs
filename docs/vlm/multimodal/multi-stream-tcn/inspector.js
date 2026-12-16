import {dimensions, page} from './tensors.js';

function axis(key, label, step) {
  return `<div class="inspect-axis">
    <label>起始${label}<input class="${key}" type="number" min="0" inputmode="numeric"></label>
    <button type="button" class="prev-${key}">前 ${step} ${label}</button>
    <button type="button" class="next-${key}">後 ${step} ${label}</button>
  </div>`;
}

export function inspector(details) {
  details.innerHTML = `
    <summary>查看完整矩陣</summary>
    <div class="inspect-controls">
      <label>矩陣<select class="operand"></select></label>
      <label hidden>通道<select class="plane"></select></label>
    </div>
    <div class="inspect-axes">${axis('row','列',8)}${axis('col','欄',6)}</div>
    <div class="inspect-range" role="status"></div>
    <div class="inspect-grid" tabindex="0" role="region" aria-label="矩陣數值，可左右捲動">
      <table></table>
    </div>`;
  const find = selector => details.querySelector(selector);
  const operand = find('.operand'), plane = find('.plane'), grid = find('.inspect-grid');
  let items, format, row = 0, col = 0;

  function cursor(key, start, size, step) {
    const input = find('.'+key);
    input.value = start;
    input.max = size-1;
    input.closest('.inspect-axis').hidden = size === 1;
    find('.prev-'+key).disabled = start === 0;
    find('.next-'+key).disabled = start+step >= size;
  }

  function render() {
    if (!details.open || !items) return;
    const {name,tensor} = items[operand.selectedIndex];
    const [planes,height,width] = dimensions(tensor);
    cursor('row',row,height,8);
    cursor('col',col,width,6);
    const {rows,columns,values} = page(tensor,plane.selectedIndex,row,col);
    const channel = planes > 1 ? `通道 ${plane.value}，` : '';
    const visible = `${channel}列 ${row}～${rows.at(-1)}，欄 ${col}～${columns.at(-1)}`;
    find('.inspect-range').textContent = `${visible}（從 0 開始）`;
    const table = find('table');
    table.setAttribute('aria-label', `${name}，${visible}`);
    const headers = columns.map(j=>`<th scope="col">${j}</th>`).join('');
    const body = rows.map((i,r) => {
      const cells = values[r].map(x=>`<td>${format(x)}</td>`).join('');
      return `<tr><th scope="row">${i}</th>${cells}</tr>`;
    }).join('');
    table.innerHTML = `<thead><tr><th>列 / 欄</th>${headers}</tr></thead><tbody>${body}</tbody>`;
  }

  function selectOperand() {
    const [planes] = dimensions(items[operand.selectedIndex].tensor);
    plane.parentElement.hidden = planes === 1;
    plane.replaceChildren(...Array.from({length:planes},(_,i)=>new Option(i,i)));
    row = col = grid.scrollLeft = 0;
    render();
  }

  for (const [key,step] of [['row',8],['col',6]]) {
    const input = find('.'+key);
    function move(n) {
      const index = Math.min(+input.max, Math.max(0, Math.trunc(n)));
      if (key === 'row') row = index;
      else {
        col = index;
        grid.scrollLeft = 0;
      }
      render();
    }
    input.onchange = () => move(+input.value);
    input.onkeydown = e => { if (e.key === 'Enter') move(+input.value); };
    find('.prev-'+key).onclick = () => move(+input.value-step);
    find('.next-'+key).onclick = () => move(+input.value+step);
  }
  operand.onchange = selectOperand;
  plane.onchange = render;
  details.ontoggle = render;
  return (operands, fmt, reset=false) => {
    items = operands;
    format = fmt;
    if (reset || !operand.options.length) {
      operand.replaceChildren(...items.map(({name,tensor},i)=>
        new Option(`${name} [${tensor.shape.join('×')}]`,i)));
      selectOperand();
    } else render();
  };
}
