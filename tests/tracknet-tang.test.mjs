import test from 'node:test';
import assert from 'node:assert/strict';
import {tang} from '../docs/vision/tasks/assets/tracknetv5/tang.js';
import {rally, positions} from '../docs/vision/tasks/assets/tracknetv5/rally.js';

const frames = rally().frames.slice(1,4);
const near = (a,b,title) => assert.ok(Math.abs(a-b)<1e-9, title+' '+a+' ≠ '+b);

test('Tang 的亮暗通道按時間交錯，固定白線沒有強烈反應',()=>{
  const {polarity} = tang(frames);
  const inactive = 0.006504255167630696, active = 0.9995821285797205;
  for(const [i,x] of [active,inactive,inactive,active].entries()){
    near(polarity[i][3][3],x,'中間幀亮球');
    near(polarity[i][7][3],inactive,'白線');
  }
  near(polarity[1][4][1], active,'前幀離開');
  near(polarity[2][2][5], active,'後幀抵達');
});

test('三個草稿依序保留第一張、乘上第一及第二個增亮通道',()=>{
  const {draft,polarity,book} = tang(frames);
  const logits = book['b-draft'][0].items.at(-1)[1];
  assert.equal(logits.length,64);
  assert.equal(book['b-encoder'].filter(s=>s.title.includes('BN')).length,10);
  assert.equal(book['b-decoder'].filter(s=>s.title.includes('BN')).length,7);
  for(const [i,frame] of draft.entries()){
    let positive = 0;
    frame.forEach((row,r)=>row.forEach((p,c)=>{
      const gate = i===0?1:polarity[2*i-2][r][c];
      near(p,logits[8*r+c][i]*gate,'草稿乘法');
      if (p>0) positive++;
    }));
    assert.equal(positive,4);
  }
});

test('四層各兩頭看完整十二個 token，各自依頭寬縮放分數',()=>{
  const {book} = tang(frames);
  for (let layer=1;layer<=4;layer++) {
    const lines=book['b-attn'+layer];
    const soft = lines.filter(s=>s.items.at(-1)[0]==='P');
    assert.equal(soft.length,2);
    const qkv = ['Q','K','V'].map(name=>lines.find(s=>s.items.at(-1)[0]===name).items.at(-1)[1]);
    for (const [head,line] of soft.entries()){
      const probabilities = line.items.at(-1)[1];
      assert.equal(probabilities.length,12);
      for (const [i,row] of probabilities.entries()) {
        assert.equal(row.length,12);
        assert.ok(row.every(p=>p>0));
        const [q,k] = qkv, j = head*2;
        const exp = k.map(key=>Math.exp((q[i][j]*key[j]+q[i][j+1]*key[j+1])/Math.SQRT2));
        const total = exp.reduce((a,b)=>a+b);
        row.forEach((p,n)=>near(p,exp[n]/total,'softmax'));
      }
    }
    const norm = lines.filter(s=>s.items.at(-1)[0]==='正規化');
    assert.equal(norm.length,2);
    for (const step of norm) {
      const residual = lines[lines.indexOf(step)-1].items[4][1];
      residual.forEach((row,i)=>{
        const ratio = 1/row.length;
        const mean = row.reduce((a,b)=>a+b)*ratio;
        const variance = row.reduce((s,v)=>s+v*v,0)*ratio-mean*mean;
        row.forEach((v,j)=>near(step.items.at(-1)[1][i][j],(v-mean)/Math.sqrt(variance+1e-5),'LayerNorm'));
      });
    }
  }
});

test('PixelShuffle 重排後先加殘差再做 sigmoid，移動球通過 8 位元門檻，靜止影像不通過',()=>{
  const {heatmaps,book,draft} = tang(frames);
  const blank = tang([frames[0],frames[0],frames[0]]).heatmaps;
  const flat = book['b-head'].find(s=>s.items.at(-1)[0]==='殘差通道').items.at(-1)[1];
  for (const [t,image] of heatmaps.entries()){
    const [x,y] = positions[t+1];
    for(const [r,row] of image.entries())for(const [c,p] of row.entries()){
      const patch = t*4 + (r>>2)*2 + (c>>2);
      const residual = flat[patch][(r%4)*4+c%4];
      near(Math.log(p/(1-p)),draft[t][r][c]+residual,'修正分數');
      assert.equal(Math.trunc(255*p)>127,r>=y && r<y+2 && c>=x && c<x+2);
      assert.ok(blank[t][r][c]<.5);
    }
  }
});
