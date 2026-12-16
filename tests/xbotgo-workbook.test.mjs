import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dependencies, operations, lesson, scores, decode } from '../docs/Xbotgo/shot/workbook.js';
const cache = new Map();
const steps = 'input split ball scene action motion audio merge fusion r1 r2 r3 r4 r5 r6 head scores'.split(' ');
function get(id,variant) {
  return Object.fromEntries(dependencies(id).map(name=>{
    const key=name+variant;
    if(!cache.has(key)) cache.set(key,decode(JSON.parse(readFileSync('docs/Xbotgo/shot/data/'+name+'.json')),variant));
    return [name,cache.get(key)];
  }));
}
for(const variant of ['A','B']) {
  test(variant+' exposes the full shapes, all sampled values and the numerical products of each step',()=>{
    let count = 0;
    for(const id of steps) for(const [op] of operations(id)){
      const {lines,note} = lesson(id,op,get(id,variant));
      assert.ok(note.length>10 && lines.length, id+op);
      for(const line of lines) {
        for (const m of line.filter(x=>typeof x!=='string')) {
          const [h,w] = m.tensor.shape.slice(-2);
          for(const i of m.rows) for(const j of m.cols){
            assert.ok(i>=0 && i<h && j>=0 && j<w, id+op+m.name+' '+i+' '+j);
            assert.ok(Number.isFinite(m.tensor.at(0,i,j)), id+op+m.name);
          }
        }
        if(line[1] !== '⋅') continue;
        count++;
        const [w,,x,,z]=line;
        assert.equal(w.tensor.shape.at(-1), x.tensor.shape.at(-2));
        assert.deepEqual(w.cols,x.rows);
        for (const i of z.rows) for(const j of z.cols) {
          const sum = w.cols.reduce((a,k)=>a+w.tensor.at(0,i,k)*x.tensor.at(0,k,j),0);
          assert.ok(Math.abs(sum-z.tensor.at(0,i,j))<1e-10,id+op+' '+i+','+j+' '+sum);
        }
      }
    }
    assert.equal(count,19);
  });
  test(variant+' pairs the two 2Hz action samples and pads the dilated window',()=>{
    const action=get('action',variant);
    const x=lesson('action','conv',action).lines[0][2].tensor;
    for(let i=0;i<96;i+=2) assert.equal(x.at(0,0,i),x.at(0,0,i+1));
    const block=get('r5',variant);
    const win=lesson('r5','conv3',block).lines[0][2].tensor;
    assert.equal(win.at(0,0,15),0);
    assert.equal(win.at(0,256,80),0);
    assert.equal(win.at(0,0,48),block.r5.act1.at(0,0,32));
    assert.equal(win.at(0,256,48),block.r5.act1.at(0,0,64));
  });
}
test('the lesson reads the two forwards without changing the signed offsets',()=>{
  const a=scores(get('scores','A')), b=scores(get('scores','B'));
  assert.ok(a[48][0]>.8 && b[48][0]<.1 && b[48][2]>.8);
  assert.ok(b[48][1]<0);
  assert.equal(a.length,96);
  assert.equal(a[48].length,5);
});
