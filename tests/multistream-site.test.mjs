import {test} from 'node:test';
import {readFileSync} from 'node:fs';
import assert from 'node:assert/strict';
import {work, operations, matrix} from '../docs/vlm/multimodal/multi-stream-tcn/workbook.js';
import {dependencies, value} from '../docs/vlm/multimodal/multi-stream-tcn/tensors.js';
import {figure} from '../docs/vlm/multimodal/multi-stream-tcn/figures.js';

const read = p => readFileSync(p,'utf8');
const route='vlm/multimodal/multi-stream-tcn/';
const root='docs/'+route;
const ids='story input acc1 acc2 gyro1 gyro2 audio1 audio2 pool phone merge fc1 fc2 head scores'.split(' ');
test('the lesson is reachable via the sidebar and a searchable overview, with all HTML chapters',()=>{
  const html=read(root+'index.html');
  assert.deepEqual([...html.matchAll(/<section id="(\w+)"/g)].map(m=>m[1]),ids);
  assert.ok(read('mkdocs.yml').includes('Multi-stream TCN: '+route+'index.html'));
  assert.ok(read('docs/vlm/README.md').includes('(multimodal/multi-stream-tcn/index.html)'));
  assert.match(html,/lang="zh-Hant"/);
  assert.match(html,/1808\.08766/);
  assert.match(html,/教學權重/);
  assert.match(html,/VALID/);
});

test('both cases resolve every workbook and its diagram, without omitting a nonzero factor',()=>{
  const files = new Map();
  for(const id of ids.slice(1,-1)) {
    const raw={};
    for(const dep of dependencies(id)) {
      if(!files.has(dep))files.set(dep,JSON.parse(read(root+'data/'+dep+'.json')));
      raw[dep]=files.get(dep);
    }
    for (const [op] of operations(id)) for (const variant of ['A','B']) {
      const {line,note}=work(id,op,raw,variant);
      assert.ok(note.length>10);
      assert.ok(figure(id,op).includes('aria-current="step"'));
      const tensors = line.filter(x=>typeof x!=='string');
      for(const {tensor,rows,cols} of tensors) for(const r of rows) for(const c of cols)
        assert.ok(Number.isFinite(value(tensor,0,r,c)),[id,op,r,c].join(' '));
      if(line[1]!=='·') continue;
      const [x,w,m]=tensors;
      if(op==='dw'){
        const [,count,k] = x.tensor.shape;
        for (const [part,shape] of [[x,[count,k]],[w,[k,1]],[m,[count,1]]]) {
          const html = matrix(part,String);
          assert.ok(html.includes(part.name+'₀ <span>['+shape.join('×')+']'));
          assert.ok(html.includes('['+part.tensor.shape.join('×')+']'));
        }
      }
      assert.deepEqual(x.cols,w.rows);
      for(const i of m.rows) for(const j of m.cols) {
        const y=x.cols.reduce((s,k)=>s+value(x.tensor,0,i,k)*w.tensor.at(k,j),0);
        assert.ok(Math.abs(y-value(m.tensor,0,i,j))<1e-12,[id,op,i,j].join(' '));
      }
    }
  }
});
