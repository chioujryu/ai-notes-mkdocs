import test from 'node:test';
import assert from 'node:assert/strict';
import {rally} from '../docs/vision/tasks/assets/tracknetv5/rally.js';
import {nycu} from '../docs/vision/tasks/assets/tracknetv5/nycu.js';
import {tang} from '../docs/vision/tasks/assets/tracknetv5/tang.js';
import {decode} from '../docs/vision/tasks/assets/tracknetv5/decode.js';

const {frames,background} = rally();
const a = nycu(frames,background), b = tang(frames.slice(1,4));
const near = (x,y,label) => assert.ok(Math.abs(x-y) < 1e-10, label+'　'+x+' ≠ '+y);

// Use the numbers a reader sees before rounding, independent of the lessons' math helpers.
const element = {
  '+': (x,y) => x+y, '−': (x,y) => x-y, '⊙': (x,y) => x*y,
  '×': (x,y) => x*y, '÷': (x,y) => x/y, '>': (x,y) => Number(x>y)
};
function equation(left,op,right,out,label) {
  const rows = left.length, cols = left[0].length;
  const r = right.length, c = right[0].length;
  if (op === '·') {
    assert.equal(cols,r,label);
    assert.equal(out.length,rows,label);
    assert.equal(out[0].length,c,label);
  } else {
    assert.ok(rows === r || rows === 1 || r === 1,label);
    assert.ok(cols === c || cols === 1 || c === 1,label);
    assert.equal(out.length,Math.max(rows,r),label);
    assert.equal(out[0].length,Math.max(cols,c),label);
  }
  out.forEach((row,i) => row.forEach((v,j) => {
    let expected = 0;
    if (op === '·') {
      for (let k=0;k<cols;k++) expected += left[i][k]*right[k][j];
    } else {
      expected = element[op](left[i%rows][j%cols],right[i%r][j%c]);
    }
    near(v,expected,label+' ['+i+','+j+']');
  }));
}

function verify({items,title,real,rule}) {
  assert.match(real,/[0-9N]×[0-9]/,title);
  assert.ok(title && rule && items.some(Array.isArray),title);
  for (const [name,m] of items.filter(Array.isArray)) {
    assert.ok(name && m.length && m[0].length,title);
    for (const row of m) {
      assert.equal(row.length,m[0].length,title+' '+name);
      assert.ok(row.every(Number.isFinite),title+' '+name);
    }
  }
  for (const [i,op] of items.entries()) {
    if (Array.isArray(op) || ['↵','→','='].includes(op)) continue;
    const x = items[i-1][1];
    if (op === '× 255 =' || op === '÷ 2 =') {
      // The second term in the box formula is checked together with its addition.
      if (items[i-2] !== '+') equation(x,op[0],[[op === '× 255 =' ? 255 : 2]],items[i+1][1],title);
      continue;
    }
    assert.ok(op === '·' || Object.hasOwn(element,op),title+' '+op);
    const y = items[i+1][1], separator = items[i+2];
    if (op === '+' && separator === '÷ 2 =') {
      equation(x,op,y.map(row => row.map(v => v/2)),items[i+3][1],title);
    } else {
      assert.equal(separator,op === '>' ? '→' : '=',title);
      equation(x,op,y,items[i+3][1],title);
    }
  }
}

for (const [version,model] of Object.entries({a,b})) {
  test((version === 'a'?'NYCU':'Tang')+' 每張算式的矩陣形狀、運算結果和座標推導都能重算', () => {
    for (const lines of Object.values(model.book)) {
      assert.ok(lines.length);
      lines.forEach(verify);
    }
    for (const heatmap of model.heatmaps) decode(heatmap,version).lines.forEach(verify);
    for (const map of [[[0]],[[1]]]) decode(map,version).lines.forEach(verify);
  });
}

test('同一球賽的第三幀在兩本講義中對齊，核對教材列出的幀差、增亮和變暗值', () => {
  const nycuInput = a.book['a-input'].at(-1).items.at(-1)[1];
  const tangInput = b.book['b-mdd'].at(-1).items.at(-1)[1];
  for (let t=0;t<3;t++) for (let p=0;p<64;p++) for (let c=0;c<3;c++) {
    const expected = frames[t+1][Math.floor(p/8)][p%8][c] / 255;
    near(nycuInput[p][4*(t+1)+c],expected,'NYCU RGB');
    near(tangInput[p][5*t+c],expected,'Tang RGB');
  }
  // (3,3) is row 27 after flattening. At the centre frame ΔRGB = (68,51,68).
  near(nycuInput[27][11],187/255,'背景差');
  near(a.book['a-motion'].at(-1).items.at(-1)[1][3][3],11/60,'D');
  for (const c of [3,9]) near(tangInput[27][c],.9995821285797205,'有變化');
  for (const c of [4,8]) near(tangInput[27][c],.006504255167630696,'無變化');
});

test('從模型對外輸出的熱圖驗證教材的兩條球路', () => {
  assert.deepEqual(a.heatmaps.map(m => decode(m,'a').point),[[1,6],[2,5],[4,4],[6,3],[7,2]]);
  assert.deepEqual(b.heatmaps.map(m => decode(m,'b').point),[[1,4],[3,3],[5,2]]);
});
