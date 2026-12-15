import test from 'node:test';
import assert from 'node:assert/strict';
import { receipt, encode, forward, ids, officialIds } from '../docs/llm/models/assets/qwen3.5/forward.js';
import { readFileSync } from 'node:fs';
import { figure } from '../docs/llm/models/assets/qwen3.5/figures.js';

const close = (x, y) => assert.ok(Math.abs(x - y) < 1e-9, x + ' ≠ ' + y);
function shape(a, rows, cols) {
  assert.equal(a.length, rows);
  for (const row of a) {
    assert.equal(row.length, cols);
    assert.ok(row.every(Number.isFinite));
  }
}

test('圖文合流保留文字，只填入兩個視覺位置', () => {
  const a = encode(receipt(true)), b = encode(receipt(false));
  shape(a.patches, 8, 24);
  shape(a.visual, 2, 4);
  shape(a.fused, 10, 4);
  assert.equal(ids.length, a.fused.length);
  assert.deepEqual(a.fused.slice(1, 3), a.visual);
  assert.deepEqual(a.fused.slice(3), b.fused.slice(3));
  assert.notDeepEqual(a.visual, b.visual);
  assert.deepEqual(a.patches.slice(0, 4), b.patches.slice(4));
  assert.deepEqual(a.patches.slice(4), b.patches.slice(0, 4));
  assert.deepEqual(a.positions.slice(0, 4), [[0,0,0], [1,1,1], [1,1,2], [3,3,3]]);
  close(a.patches[0][0], 1);
});

const total = a => a.reduce((s,v) => s+v,0);
test('三層遞迴、一層因果注意力，每層各做一次專家路由', () => {
  const r=forward(receipt(true));
  assert.equal(r.layers.length,4);
  for (const [i,layer] of r.layers.entries()) {
    shape(layer.y,10,4);
    for (const row of layer.routes) {
      assert.equal(row.filter(v=>v>0).length,2);
      close(total(row),1);
    }
    if (i<3) {
      assert.equal(layer.states.length,2);
      shape(layer.states[1][9],2,2);
    } else {
      for (const head of layer.attention) head.forEach((row,i) => {
        close(total(row),1);
        assert.ok(row.slice(i+1).every(x => x===0));
      });
    }
  }
  const other=forward(receipt(false));
  r.layers.forEach(({y},i)=>assert.deepEqual(y[0],other.layers[i].y[0]));
  close(total(r.probs[0]),1);
});

test('固定權重，交換勾選位置才會改變下一個 token', () => {
  const left=receipt(true);
  const other=left.map(row=>[...row.slice(4), ...row.slice(0,4)]);
  const a=forward(left), b=forward(other);
  assert.equal(a.id,9);
  assert.equal(b.id,10);
  assert.ok(a.probs[0][9]>b.probs[0][9]);
  assert.deepEqual(a.book.output.find(l=>l.title==='LM Head').items[2],
                   b.book.output.find(l=>l.title==='LM Head').items[2]);
});

test('導覽、圖及數學步驟互相對得上，並且只有目前的步驟被標出',()=>{
  const html=readFileSync('docs/llm/models/qwen3.5.html','utf8');
  assert.match(readFileSync('mkdocs.yml','utf8'),/Qwen3\.5: llm\/models\/qwen3\.5\.html/);
  const steps=[...html.matchAll(/<section id="([^"]+)"/g)].map(m=>m[1]);
  assert.deepEqual(steps,['story',...Object.keys(forward(receipt(true)).book),'compare']);
  for(const key of steps) {
    const tag=html.match(new RegExp('<section id="'+key+'"[^>]*>'))[0];
    const detail=tag.match(/data-fig="([^"]+)"/)?.[1];
    for (const name of new Set(['model',detail].filter(Boolean))) {
      const svg=figure(name,key);
      assert.equal((svg.match(/aria-current="step"/g)||[]).length,1,key);
      assert.ok(svg.split('aria-current="step"')[0].split('<a ').at(-1).includes('#'+key+'"'));
      for(const [,target] of svg.matchAll(/href="#([^"]+)"/g)) assert.ok(steps.includes(target));
    }
  }
});

test('官方輸入的每個視覺位置都對應一組 2×2 patch', () => {
  assert.equal(officialIds.length,83);
  assert.equal(officialIds[0],248053);
  assert.deepEqual(officialIds.slice(1,73),Array(192/32*384/32).fill(248056));
  assert.deepEqual(officialIds.slice(73),[248054,138031,96150,99717,96221,100861,102897,10992,96517,4960]);
});

test('逐步驗算講義中列出的每個矩陣乘法、加法與非有限值',()=>{
  for(const left of [true,false]){
    const {book}=forward(receipt(left));
    for(const {items,title,real} of Object.values(book).flat()){
      assert.ok(real.includes('×'),title);
      for(const [i,part] of items.entries()) {
        if(part==='=') assert.ok(!items[i+2] || ['↵','→'].includes(items[i+2]),title+' 必須分行');
      }
      for (const m of items.filter(Array.isArray)) {
        const x=m[1];
        assert.ok(x.length && x[0].length,title);
        for (const row of x) {
          assert.equal(row.length,x[0].length,title);
          assert.ok(row.every(v=>Number.isFinite(v)||v===-Infinity),title);
        }
      }
      for(let i=1;i<items.length-3;i++){
        if(!['·','+','−','⊙','÷','×'].includes(items[i]) || items[i+2]!=='=')continue;
        const [,a]=items[i-1], [,b]=items[i+1], [,c]=items[i+3];
        if(items[i]==='·'){
          assert.equal(a[0].length,b.length,title);
          shape(c,a.length,b[0].length);
          for(const [j,row] of c.entries()){
            const expected=Array(b[0].length).fill(0);
            for(const [k,col] of a[j].entries()) b[k].forEach((v,l)=>{expected[l]+=col*v;});
            row.forEach((v,l)=>close(v,expected[l]));
          }
        }else{
          const op=items[i];
          c.forEach((row,j)=>row.forEach((v,k)=>{
            const u=a[j%a.length][k%a[0].length], w=b[j%b.length][k%b[0].length];
            const z=op==='+'?u+w:op==='−'?u-w:op==='÷'?u/w:u*w;
            if(!Number.isFinite(z))assert.equal(v,z,title);
            else close(v,z);
          }));
        }
      }
    }
  }
});

import { productPreview, officialPositions } from '../docs/llm/models/assets/qwen3.5/forward.js';
test('大矩陣節選保留完整內積，位置和 ID 共用 83 欄',()=>{
  assert.deepEqual(officialPositions[13],[1,2,1]);
  assert.deepEqual(officialPositions[72],[1,6,12]);
  assert.deepEqual(officialPositions[82],[22,22,22]);
  for(const left of [true,false]){
    const {book}=forward(receipt(left));
    const preview=productPreview(book.output.find(line=>line.title==='LM Head'));
    assert.equal(preview[0][2],'1×4096');
    assert.equal(preview[2][2],'4096×248320');
    assert.equal(preview[4][2],'1×248320');
    for(const line of Object.values(book).flat()){
      const sample=productPreview(line);
      if(!sample)continue;
      close(sample[4][1][0][0],line.items[4][1][0][0]);
    }
  }
});
