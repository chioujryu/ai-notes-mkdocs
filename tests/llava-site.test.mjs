import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {figure} from '../docs/vlm/generative/llava/figures.js';

const root = 'docs/vlm/generative/llava/';
const read = p => readFileSync(p,'utf8');
const lessons = ['A','B'].map(k=>JSON.parse(read(root+k+'.json')));
const close = (a,b,tol=2e-5)=>assert.ok(Math.abs(a-b)<tol, a+' ≠ '+b);
const numericRows = matrix => matrix.v.map(row=>row.filter(Number.isFinite)).filter(row=>row.length);
const sum = a=>a.reduce((s,v)=>s+v,0);

const flat = m=>numericRows(m).flat();
function checkBinary(line, apply) {
  const [left,,right,,result] = line;
  const a=flat(left), b=flat(right);
  flat(result).forEach((v,i)=>close(v,apply(a[i],b[i])));
}

test('both runs retain the intermediate arithmetic in every transformer layer',()=>{
  for(const {chapters:c} of lessons){
    for (const id of ['va','la','ffn','cache']) for (const layer of c[id]){
      for (const {lines} of layer){
        for (const line of lines){
          if (line[1]==='+' && line[3]==='=' && ['R','X′'].includes(line[4].name))
            checkBinary(line,(a,b)=>a+b);
          if (line[1]==='⊙' && line[3]==='=' && ['H','A','SiLU'].includes(line[4].name))
            checkBinary(line,(a,b)=>a*b);
          if(line[1]==='→ σ'){
            const input=flat(line[0]);
            flat(line[2]).forEach((v,i)=>close(v,1/(1+Math.exp(-input[i]))));
          }
          if(line[0]==='√('){
            const squares=flat(line[1]);
            flat(line.at(-1)).forEach((v,i)=>close(v,Math.sqrt(squares[i]+.00001)));
          }
          if(line[1]==='÷' && line[2].name==='分母'){
            const x=numericRows(line[0]), den=flat(line[2]);
            numericRows(line[4]).forEach((r,i)=>r.forEach((v,j)=>close(v,x[i][j]/den[i])));
          }
        }
      }
    }
    for(const layer of c.la){
      const mask=layer.find(g=>g.op==='mask').lines[0][2];
      assert.deepEqual(mask.v.filter(r=>r.includes(0)).map(r=>r.filter(v=>v==='−∞').length),[3,2,1,0]);
    }
    for (const layer of c.cache) {
      const append=layer.find(g=>g.op==='append');
      for(const [a,,b,,v] of append.lines) {
        assert.deepEqual(a.shape,[32,637,128]);
        assert.deepEqual(b.shape,[32,1,128]);
        assert.deepEqual(v.shape,[32,638,128]);
        assert.deepEqual(flat(v),[...flat(a),...flat(b)]);
      }
    }
  }
});

test('LLaVA is linked from both navigation and the searchable overview',()=>{
  const href = 'vlm/generative/llava/index.html';
  assert.ok(read('mkdocs.yml').includes('LLaVA: '+href));
  assert.ok(read('docs/vlm/README.md').includes('(generative/llava/index.html)'));
  const html=read(root+'index.html');
  const ids=[...html.matchAll(/<section id="(.*?)"/g)].map(m=>m[1]);
  assert.deepEqual(ids,['story', ...Object.keys(lessons[0].chapters)]);
  assert.equal(html.match(/class="pain"/g).length,17);
  for (const {chapters} of lessons) {
    assert.deepEqual(Object.keys(chapters),ids.slice(1));
    for (const [id,layers] of Object.entries(chapters)) {
      assert.equal(layers.length,['vq','va'].includes(id)?24:['lq','la','ffn','cache'].includes(id)?32:1);
      for (const group of layers[0]){
        const svg=figure(id,false,group.op,1);
        assert.equal((svg.match(/aria-current="step"/g)||[]).length,1);
        const active = svg.match(/<a [^>]*aria-current="step"[^>]*>/)[0];
        assert.ok(active.includes('data-target="'+id+'"') && active.includes('data-op="'+group.op+'"'),id+'/'+group.op);
      }
    }
  }
});

test('all workbook shapes, full-support projections and ellipses are consistent',()=>{
  let multiplications=0;
  for(const {chapters} of lessons) for(const group of Object.values(chapters).flat(2)){
    assert.ok(group.title && group.note && group.lines.length);
    for(const line of group.lines){
        if (line[1]==='÷' && line[2].name==='列和') {
          assert.deepEqual(line[0].shape,line[4].shape);
          assert.deepEqual(line[2].shape,[...line[0].shape.slice(0,-1),1]);
        }
      for (const x of line.filter(x=>typeof x!=='string')){
        assert.ok(x.name&&x.shape.every(d=>d>0&&Number.isInteger(d)));
        assert.ok(x.v.length && x.v.every(r=>r.length===x.v[0].length));
        assert.ok(x.v.flat().every(v=>Number.isFinite(v)||['−∞','⋯','⋮','⋱'].includes(v)));
        if(x.v.flat().some(v=>['⋯','⋮','⋱'].includes(v))) assert.ok(x.at);
      }
      const [a,op,w,eq,out]=line;
      if(op!=='·'||eq!=='=')continue;
      assert.equal(a.shape.at(-1),w.shape.at(-2));
      assert.deepEqual(out.shape.slice(-2),[a.shape.at(-2),w.shape.at(-1)]);
      if(!w.name.startsWith('W')) continue;
      const values=numericRows(a), weights=numericRows(w), expected=numericRows(out);
      values.forEach((r,i)=>expected[i].forEach((v,j)=>close(sum(r.map((x,k)=>x*weights[k][j])),v)));
      multiplications++;
    }
  }
  assert.ok(multiplications>1000);
});

test('same question, opposite colors, same termination and full softmax',()=>{
  assert.deepEqual(lessons[0].facts.ids,lessons[1].facts.ids);
  assert.deepEqual(lessons[0].facts.rgb,[...lessons[1].facts.rgb].reverse());
  for (const [k,{facts:f}] of lessons.entries()){
    assert.equal(f.ids[35],-200);
    assert.equal(f.ids.length-1+576,f.length);
    assert.equal(f.length,637);
    assert.equal(f.pieces[f.direction-575],'▁left');
    assert.deepEqual(f.focus,[329,340]);
    assert.deepEqual(f.rounds.map(r=>r.token),[k?7933:2654,2]);
    assert.equal(f.stop,'</s>');
    assert.ok(f.maxError<1e-5);
    for(const [i,{p,logits}] of f.rounds.entries()){
      const den=31997+sum(logits.map(Math.exp));
      logits.forEach((v,j)=>close(Math.exp(v)/den,p[j],1e-12));
      close(sum(p)+31997/den,1,1e-12);
      assert.equal(Math.max(...p),p[i?2:k]);
    }
    assert.ok(f.attention[0][2]>.99 && f.attention[1][0]>.9);
    f.projected.forEach(([v],i)=>close(v,.1*f.colorInputs[i]+.02));
  }
});
