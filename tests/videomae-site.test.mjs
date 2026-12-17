import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';

const read = p => readFileSync(p, 'utf8');
const page = 'docs/video/videomae/';
test('VideoMAE can be found in Models, Video and Video Understanding', () => {
  assert.match(read('mkdocs.yml'),/VideoMAE: video\/videomae\/index.html/);
  assert.match(read('docs/video/README.md'),/## VideoMAE[\s\S]*\(videomae\/index.html\)/);
  assert.match(read('docs/vision/tasks/video-understanding.md'),/\.\.\/\.\.\/video\/videomae\/index.html/);
  const html = read(page+'index.html');
  assert.match(html,/lang="zh-Hant"/);
  assert.deepEqual([...html.matchAll(/<section id="(\w+)"/g)].map(x=>x[1]),
    'story input tube project pos mask encoder bridge join decoder head target loss transfer'.split(' '));
  for (const word of ['CC BY 4.0','CC BY-NC 4.0','2203.12602','677','678','2,162,688','89.80%','LayerNorm','GELU','Softmax','MSE','<noscript>'])
    assert.ok(html.includes(word),word);
});

test('Every displayed numerical window has valid coordinates, shape and values', () => {
  const data = name => JSON.parse(read(page+'data/'+name+'.json'));
  const meta = data('meta');
  assert.equal(meta.visible.length,20);
  assert.equal(meta.frames[6],85);
  assert.ok(meta.mse>0);
  const ids = 'input tube project pos mask bridge join head target loss'.split(' ');
  for (const [key,depth] of [['encoder',12],['decoder',4]])
    for (let i=1;i<=depth;i++) ids.push(key+i);
  for (const id of ids) {
    const {groups,heat} = data(id);
    if (heat) assert.ok(Math.abs(1-heat.flat(2).reduce((v,p)=>v+(p??0),0)) < 1e-5);
    assert.ok(groups.length);
    for (const {title,note,lines} of groups) {
      assert.ok(title && note && lines.length);
      for (const v of lines.flat().filter(x=>typeof x !== 'string')) {
        const [h,w] = [1,1,...v.shape].slice(-2);
        assert.equal(v.at.length,Math.max(0,v.shape.length-2));
        v.at.forEach((x,i)=>assert.ok(x>=0 && x<v.shape[i]));
        assert.equal(v.rows.length,v.v.length);
        for (const [indices,n] of [[v.rows,h],[v.cols,w]]) {
          assert.ok(indices.every((x,i)=>x>=0 && x<n && (!i || x>indices[i-1])));
          if (n<=6) assert.equal(indices.length,n);
        }
        assert.ok(v.v.every(row=>row.length===v.cols.length && row.every(Number.isFinite)));
      }
    }
  }
});
