import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';

const source='vision/tasks/tracknetv5.html';
test('從 Vision 的 Tasks 進入繁中筆記，再回首頁',()=>{
  assert.match(readFileSync('mkdocs.yml','utf8'), /Tasks:[^]*?Video Understanding: vision\/tasks\/video-understanding\.md\s+- TrackNetv5: vision\/tasks\/tracknetv5\.html/);
  const html=readFileSync('docs/'+source,'utf8');
  assert.match(html, /lang="zh-Hant"/);
  assert.match(html, /href="\.\.\/\.\.\/"/);
  for(const url of ['TracknetV5_26.pdf','2512.02789v4','91161617','779d78f4']) assert.ok(html.includes(url));
});

test('從每一節回看模型圖，總圖與放大圖都能指出本節和相符的算式',async()=>{
  const {figure}=await import('../docs/vision/tasks/assets/tracknetv5/figures.js');
  const {nycu}=await import('../docs/vision/tasks/assets/tracknetv5/nycu.js');
  const {tang}=await import('../docs/vision/tasks/assets/tracknetv5/tang.js');
  const {rally}=await import('../docs/vision/tasks/assets/tracknetv5/rally.js');
  const {frames,background}=rally();
  const book={...nycu(frames,background).book,...tang(frames.slice(1,4)).book};
  const ids=Array.from(readFileSync('docs/'+source,'utf8').matchAll(/<section id="([^"]+)"/g),m=>m[1]);
  assert.deepEqual(ids,['story','input',...Object.keys(book),'result','compare']);
  for (const id of ids) for (const detail of [false,true]) {
    const steps=book[id]?.length||1;
    for(let i=0;i<steps;i++){
      const {svg}=figure(id,i,detail);
      const links=Array.from(svg.matchAll(/<a href="#([^"]+)"([^>]*)>/g));
      assert.deepEqual(links.filter(m=>m[2].includes('aria-current="step"')).map(m=>m[1]),[id]);
      if(detail && id==='b-head' && i>0){
        const first=1+2*Math.floor((i-1)/2);
        const pair=links.map(m=>m[2].match(/data-line="(\d+)"/)).filter(Boolean).map(m=>+m[1]);
        assert.deepEqual(pair,[0,first,first+1],'熱圖和 PixelShuffle 要留在同一幀');
      }
      for(const [,target,attrs] of links) {
        assert.ok(ids.includes(target),target);
        const n=attrs.match(/data-line="(\d+)"/);
        if(n) assert.ok(+n[1]<book[target].length,target+' no such step');
      }
    }
  }
});
