import test from 'node:test';
import assert from 'node:assert/strict';
import {forward, source, features} from '../docs/deepop-research/assets/model.js';
import {productPreview} from '../docs/javascripts/lesson-math.js';

const near=(a,b)=>assert.ok(a===b || Math.abs(a-b)<1e-8, a+' ≠ '+b);
const total=row=>row.reduce((a,b)=>a+b,0);
test('30 個時間點產生 15 組視覺片段，兩張關鍵幀另算',()=>{
  const v=source('4B');
  assert.equal(v.ids.length,2890);
  assert.equal(v.ids.filter(t=>t===248057).length,2700);
  assert.equal(v.ids.filter(t=>t===248053).length,15);
  assert.equal(source('9B','A').ids.length,465);
  assert.equal(source('9B','B').ids.length,467);
  for(const branch of ['A','B']){
    const p=source('9B',branch).ids;
    assert.equal(p.filter(t=>t===248056).length,360);
    assert.deepEqual(p.slice(-2),[36,15]);
  }
});
test('4B 取證，分段表示不混入回覆，32 層皆有殘差與稠密 FFN',()=>{
  const r=forward('4B');
  assert.equal(r.token,'2');
  assert.equal(r.layers.length,32);
  assert.equal(r.vision.length,24);
  assert.notDeepEqual(r.patches[0].slice(0,2),r.patches[1].slice(0,2));
  const h=features();
  assert.equal(h.length,7);
  assert.equal(new Set(h.map(x=>x.join())).size,7);
  assert.deepEqual(h[2],r.last[0]);
  for(const [i,l] of r.layers.entries()){
    assert.equal(l.y[0].length,4);
    assert.deepEqual(l.x,i?r.layers[i-1].y:r.fused);
    if(i%4!==3)assert.equal(l.states[0].length,r.fused.length);
    else for(const h of l.attention) h.forEach((row,t)=>{
      near(total(row),1);
      assert.ok(row.slice(t+1).every(v=>v===0));
    });
  }
});
test('9B 共享輸入證據和權重，僅改目標，合法數字導向不同片段',()=>{
  const a=forward('9B','A'), b=forward('9B','B');
  assert.equal(a.vision.length,27);
  assert.deepEqual(a.visual,b.visual);
  assert.deepEqual(a.head,b.head);
  assert.deepEqual(a.ids.filter((id,i)=>id!==b.ids[i]).length,1);
  assert.equal(a.token,'5');
  assert.equal(b.token,'4');
  for(const r of [a,b]){
    near(total(r.probs[0]),1);
    assert.equal(r.probs[0].filter(v=>v>0).length,2);
  }
});
