import test from 'node:test';
import assert from 'node:assert/strict';
import {forward, features} from '../docs/deepop-research/assets/model.js';
import {temporal} from '../docs/deepop-research/assets/temporal.js';
import {events} from '../docs/deepop-research/assets/story.js';
import {gelu, tanhGelu, productPreview} from '../docs/javascripts/lesson-math.js';

function near(actual,expected,where) {
  if (actual!==expected && !(Math.abs(actual-expected)<1e-9)) {
    assert.fail(where+'　'+actual+' ≠ '+expected);
  }
}

const binary = {
  '+': (a,b)=>a+b, '−': (a,b)=>a-b, '×': (a,b)=>a*b,
  '⊙': (a,b)=>a*b, '÷': (a,b)=>a/b,
};

// Read the same equations the student sees. No calls to the model's arithmetic.
function verifyEquation(a,op,b,c,title) {
  const multiply = op==='·';
  const rows = multiply ? a.length : Math.max(a.length,b.length);
  const cols = multiply ? b[0].length : Math.max(a[0].length,b[0].length);
  assert.equal(c.length,rows,title);
  assert.equal(c[0].length,cols,title);
  if (multiply) assert.equal(a[0].length,b.length,title);
  else for (const x of [a,b]) {
    assert.ok([1,rows].includes(x.length) && [1,cols].includes(x[0].length),title);
  }
  for (const [i,row] of c.entries()) {
    for (const [j,value] of row.entries()) {
      const expected = multiply
        ? a[i].reduce((s,x,k)=>s+x*b[k][j],0)
        : binary[op](a[i%a.length][j%a[0].length],b[i%b.length][j%b[0].length]);
      near(value,expected,title);
    }
  }
}

function verifyPreview(line) {
  const {real,items,title} = line;
  const preview = productPreview(line);
  // Position interpolation and one-hot lookup use a different representation.
  if (items[1]!=='·' || items[0][0]==='one-hot' || items[2][0]==='四角') return;
  assert.ok(preview,title);
  const [a,,b,,c] = preview;
  assert.equal(a[2]+' · '+b[2]+' → '+c[2],real,title);
  const [m,k] = a[2].split('×').map(Number);
  const [inner,n] = b[2].split('×').map(Number);
  assert.equal(inner,k,title);
  assert.equal(c[2],m+'×'+n,title);
  // The full-size demonstration splits each weight across its replicas, so
  // even at the far corner the sum must match the corresponding small cell.
  const small = items[4][1];
  const axes = size=>size<=4 ? Array.from({length:size},(_,i)=>i) : [0,1,null,size-1];
  axes(m).forEach((i,r)=>axes(n).forEach((j,s)=>{
    if (i===null || j===null) return;
    near(c[1][r][s],small[i%small.length][j%small[0].length],title);
  }));
}

function verifyPage(lines) {
  assert.ok(lines.length>0);
  for (const [index,line] of lines.entries()) {
    const {title,real,items} = line;
    assert.match(real,/\d+×\d+/,title);
    for (const [name,x] of items.filter(Array.isArray)) {
      assert.ok(name && x.length && x[0].length,title);
      for (const row of x) {
        assert.equal(row.length,x[0].length,title);
        for (const v of row) {
          if (!Number.isFinite(v)) {
            assert.equal(v,-Infinity,title);
            assert.ok(['M','候選','分數','差','遮罩後','遮罩','合法分數'].includes(name),title);
          }
        }
      }
    }
    for (const [j,part] of items.entries()) {
      if (part!=='=') continue;
      verifyEquation(items[j-3][1],items[j-2],items[j-1][1],items[j+1][1],title);
      assert.ok(!items[j+2] || ['↵','→'].includes(items[j+2]),title);
    }
    if (items[0][0]==='exp(差)') {
      // Independently evaluate softmax from unshifted scores, including masks.
      const scores = lines[index-1].items[0][1];
      scores.forEach((row,i)=>{
        const total = row.reduce((s,x)=>s+Math.exp(x),0);
        row.forEach((x,j)=>near(items.at(-1)[1][i][j],Math.exp(x)/total,title));
      });
    }
    if (items[0][0]==='補零後') {
      const [[,padded],[,kernel],,[,out]] = items;
      out.forEach((row,i)=>row.forEach((v,j)=>{
        const window = padded.slice(i,i+4);
        near(v,window.reduce((s,x,t)=>s+x[j]*kernel[j][t],0),title);
      }));
    }
    if (items[0][0]==='a' && items[2][0]==='θ') {
      // Recover the expected rotation in polar coordinates instead of copying
      // the pairwise cosine/sine products from the walkthrough.
      const [[,a],[,b],[,theta]] = items;
      const rotated = lines[index+1].items.at(-1)[1];
      a.forEach((row,i)=>row.forEach((v,j)=>{
        const radius = Math.hypot(v,b[i][j]);
        const radians = Math.atan2(b[i][j],v)+theta[i][j];
        near(rotated[i][j],radius*Math.cos(radians),title);
        near(rotated[i][j+row.length],radius*Math.sin(radians),title);
      }));
    }
    verifyPreview(line);
  }
}

for (const [model,branch] of [['4B','A'],['9B','A'],['9B','B']]) {
  test(model+' '+branch+' 全部視覺層、解碼層與輸出算式可重算',()=>{
    const run = forward(model,branch);
    const sizes = model==='4B'
      ? ['10800×1536','1536×1024','10800×1024','2560×248320']
      : ['1440×1536','1536×1152','1440×1152','4096×248320'];
    const patch = productPreview(run.book.patch[0]);
    const lm = productPreview(run.book.output.find(line=>line.title==='LM Head'));
    assert.deepEqual([patch[0][2],patch[2][2],patch[4][2],lm[2][2]],sizes);
    for (const page of Object.values(run.book)) verifyPage(page);
    for (const block of run.vision) verifyPage(block.lines);
    for (const layer of run.layers) {
      for (const page of Object.values(layer.pages)) verifyPage(page);
    }
    if (model==='9B') {
      assert.notDeepEqual(run.patches.slice(0,4),run.patches.slice(4),'兩個片段的關鍵幀應有差別');
      assert.notDeepEqual(run.visual[0],run.visual[1]);
    }
  });
}

test('從七段實際小算例的 4B 輸出逐項驗算時序模型、三個預測頭與束搜尋',()=>{
  const {book} = temporal(features(),events);
  for (const page of Object.values(book)) verifyPage(page);
});

test('合併器的標準常態 GELU 與視覺 FFN 的 tanh 近似有別',()=>{
  near(gelu(1),0.8413447460685429,'Φ(1)');
  near(gelu(-2),-0.0455002638963584,'−2Φ(−2)');
  near(tanhGelu(1),0.8411919906082768,'GELU tanh');
});
