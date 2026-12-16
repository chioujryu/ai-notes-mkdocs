import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {courses} from '../docs/foundations/losses/assets/courses.js';
import {diagram, equation, format} from '../docs/foundations/losses/assets/render.js';

const root='docs/foundations/losses/';
const nav=readFileSync('mkdocs.yml','utf8');
const index=readFileSync('docs/foundations/README.md','utf8');
test('顯示精度略過浮點殘差，仍能看見 Dice 的 ε',()=>{
  assert.equal(format(0.8-0.6-0.2,8),'0');
  assert.equal(Number(format(1e-5,4)),1e-5);
});
test('保留五個舊網址，另有五個進階頁',()=>{
  assert.equal(courses.length,10);
  assert.deepEqual(courses.slice(0,5).map(c=>c[0]),['cross-entropy','bce-loss','focal-loss','dice-iou-loss','mse_mae-loss']);
});
for (const [slug] of courses) {
  test(slug+' · 導覽、圖文對應、逐步數值與實際尺寸',async()=>{
    const path='losses/'+slug+'/index.html';
    assert.ok(nav.includes('foundations/'+path) && index.includes('('+path+')'));
    const html=readFileSync(root+slug+'/index.html','utf8');
    const steps=Array.from(html.matchAll(/<section ([^>]+)>([\s\S]*?)<\/section>/g),([,tag,body])=>{
      const attr=name=>tag.match(new RegExp(name+'="([^"]*)"'))?.[1];
      return {id:attr('id'),block:attr('data-block'),shape:attr('data-shape'),side:attr('data-side'),from:attr('data-from'),body};
    });
    assert.ok(steps.length>=5 && steps.length<=9);
    assert.equal(new Set(steps.map(s=>s.id)).size,steps.length);
    assert.equal(steps[0].id,'story');
    const fig=diagram(steps);
    for(const s of steps) {
      assert.ok(s.block && s.shape && fig.includes('href="#'+s.id+'"'),s.id);
      assert.ok(fig.includes(s.block));
    }
    const {forward,visual}=await import('../'+root+slug+'/model.js');
    const a=forward('A'),b=forward('B');
    assert.notDeepEqual(a.metrics,b.metrics);
    assert.deepEqual(Object.keys(a.metrics),Object.keys(b.metrics));
    for (const run of [a,b]) {
      assert.ok(Object.values(run.metrics).every(Number.isFinite));
      const sections=steps.filter(s=>s.body.includes('data-calc'));
      assert.deepEqual(Object.keys(run.book).sort(),sections.map(s=>s.id).sort());
      let views=0;
      for(const {id} of sections) {
        assert.ok(run.book[id].length,id);
        for (const line of run.book[id]) {
          assert.ok(line.title && line.rule && line.real,id);
          const markup=equation(line,4);
          assert.doesNotMatch(markup,/NaN|undefined|Infinity/);
          if(line.items[1]==='·'){
            assert.match(markup,/data-preview/,line.title);
            const [[,left],,[,right],,[,output]]=line.items;
            assert.equal(left[0].length,right.length);
            assert.equal(output.length,left.length);
            assert.equal(output[0].length,right[0].length);
            for(const [i,row] of output.entries())for(const [j,actual] of row.entries()){
              const expected=left[i].reduce((sum,x,k)=>sum+x*right[k][j],0);
              assert.ok(Math.abs(expected-actual)<1e-10,line.title);
            }
          }
          if(markup.includes('data-preview'))views++;
          for (const item of line.items) {
            if(typeof item==='string')continue;
            const [name,x,shape]=item;
            if(typeof x==='number')assert.ok(Number.isFinite(x));
            else {
              assert.ok(x.length && x[0].length && x.every(row=>row.length===x[0].length && row.every(Number.isFinite)),id+' '+name);
              if(shape && /^\d+(×\d+)*$/.test(shape))assert.equal(shape.split('×').reduce((x,y)=>x*y,1),x.flat().length,name);
            }
          }
        }
      }
      assert.ok(views>0,'需要真實尺寸矩陣示範');
      assert.match(steps[0].body,/data-visual/);
      for(const [,key] of html.matchAll(/data-visual="(.*?)"/g)){
        const svg=visual(key,run,n=>format(n,4));
        if(steps[0].body.includes('data-visual="'+key+'"'))assert.match(svg,/<figure/);
        assert.doesNotMatch(svg,/undefined|NaN|Infinity/);
      }
    }
  });
}
