import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync,existsSync} from 'node:fs';

const path='docs/vision/tasks/assets/tracknetv6/';
const {chapters,facts,scales}=JSON.parse(readFileSync(path+'trace.json','utf8'));
const close=(a,b,eps=2e-6)=>assert.ok(Math.abs(a-b)<eps,a+' ≠ '+b);
const sum=arr=>arr.reduce((n,x)=>n+x,0);
const dot=(a,b)=>sum(a.map((x,i)=>x*b[i]));

test('每張圖與每個數值切片都有資料，批次與卷積尺寸一致',()=>{
  const html=readFileSync('docs/vision/tasks/tracknetv6.html','utf8');
  assert.equal(html.match(/class="workbook"/g).length,21);
  assert.equal(Object.keys(chapters).length,21);
  for(const name of [...Object.keys(scales),'frame1','frame2','frame3']) assert.ok(existsSync(path+name+'.png'));
  for(const [id,groups] of Object.entries(chapters)){
    assert.ok(html.includes('id="'+id+'"'));
    assert.ok(groups.length);
    for(const {lines} of groups) for(const line of lines){
      for(const item of line.filter(i=>typeof i!=='string')){
        assert.ok(item.shape.every(n=>Number.isInteger(n)&&n>0));
        assert.ok(item.v.flat().length>0 && item.v.flat().every(Number.isFinite));
        assert.ok(item.v.every(row=>row.length===item.v[0].length));
        assert.ok(item.v[0].length<=item.shape.at(-1));
        assert.ok(item.v.length<=(item.shape.at(-2)??1));
      }
      if(line[2]==='展開'){
        const [, , ,a, ,b, ,c]=line;
        assert.equal(a.shape[1],b.shape[0]);
        assert.deepEqual(c.shape,[a.shape[0],b.shape[1]]);
        a.v.forEach((r,i)=>c.v[i].forEach((value,j)=>close(dot(r,b.v.map(w=>w[j])),value)));
      }
    }
  }
  const convs=[1,2,3,4,5].map(i=>chapters['e'+i].flatMap(g=>g.lines).filter(l=>l[2]==='展開'));
  assert.deepEqual(convs.map(c=>c.length),[2,2,3,3,3]);
  convs.forEach((c,i)=>assert.deepEqual(c.at(-1).at(-1).shape,[1,[64,128,256,512,512][i],288/(2**i),512/(2**i)]));
});

test('實際球點的 BGR、第一層九通道差值及三路 Haar 可從顯示數字驗算',()=>{
  const [a,b,c]=facts.colors.map(([blue,green,red])=>(blue+green*2+red)/1020);
  close(chapters.e1[0].lines[0].at(-1).v[1][1],b-(a+c)/2);
  for(const group of chapters.haar){
    const [p,q,r,s]=group.lines.at(-3)[0].v.flat();
    const bands=group.lines.at(-1).slice(0,4).map(x=>x.v[1][1]);
    [p+q+r+s,p+q-r-s,p-q+r-s,p-q-r+s].forEach((x,i)=>close(bands[i],x/2));
  }
});

test('四階 QK 全長內積、46 欄聚合及 576 個位置的歸一化',()=>{
  assert.equal(facts.products.length,4);
  facts.products.forEach(([q,k,value],j)=>{
    assert.equal(q.length,64);
    close(dot(q,k),value);
    const {row,scores,alpha}=facts.attention[j];
    assert.equal(row.length,46);
    assert.equal(scores.length,576);
    close(value,row[31]);
    close(scores[335],(Math.max(...row)+sum(row)/46)/8);
    const z=sum(scores.map(Math.exp));
    alpha.forEach((p,i)=>close(p,Math.exp(scores[i])/z,1e-7));
    close(sum(alpha),1);
  });
});

test('AB、AM 的每一格都套用正確歷史係數，對齊插值的四個權重加總為 1',()=>{
  const rules={
    am2:[[[1],4],[[1,1],8]], am3:[[[3,-1],8],[[5,8,-1],48]],
    am4:[[[23,-16,5],48],[[9,19,-5,1],96]], ab4:[[[55,-59,37,-9],96]]
  };
  for(const [key,stages] of Object.entries(rules)){
    stages.forEach(([coef,divisor],i)=>{
      const {lines}=chapters[key][i*2];
      const last=lines.at(-1);
      last.at(-1).v.flat().forEach((out,k)=>{
        const slopes=coef.map((_,j)=>lines[j][0].v.flat()[k]);
        close(out,last[0].v.flat()[k]+dot(slopes,coef)/divisor);
      });
    });
  }
  const resizes=Object.values(chapters).flat().flatMap(g=>g.lines).filter(l=>String(l[0]).includes('對齊角點'));
  assert.ok(resizes.length>=16);
  for(const line of resizes){
    close(sum(line[5].v.flat()),1);
    close(dot(line[3].v.flat(),line[5].v.flat()),line[9].v[0][0],1e-5);
  }
});

test('四頭混合的單點分數與球場上的框中心一致',()=>{
  const {row,weights,p,scores}=facts.probe;
  assert.equal(row.length,12);
  p.forEach((prob,i)=>{
    const z=dot(row,weights.map(r=>r[i]))-4;
    close(z,scores[i]);
    close(prob,1/(1+Math.exp(-z)));
  });
  assert.deepEqual(p.map(v=>v>.5),[false,true,false]);
  assert.deepEqual(facts.detections[1].center,[243,164]);
  for(const {box:[x,y,w,h],center,original} of facts.detections){
    assert.deepEqual(center,[Math.floor(x+w/2),Math.floor(y+h/2)]);
    assert.deepEqual(original,center.map(v=>Math.floor(v*2.5)));
  }
});
