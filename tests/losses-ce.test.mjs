import {test} from 'node:test';
import assert from 'node:assert/strict';
import {forward, classify} from '../docs/foundations/losses/cross-entropy/model.js';

function near(a,b) {
  assert.ok(Math.abs(a-b)<1e-11, a+' ≠ '+b);
}

test('刮傷被分成正常時，驗算線性分數到單筆 CE',()=>{
  const a=forward('A'), b=forward('B');
  const output=line=>line.items.at(-1)[1];
  const [s,z]=a.book.head.map(output);
  [.76,.1,-.42].forEach((v,i)=>near(s[0][i],v));
  [1.2,.3,-.8].forEach((v,i)=>near(z[0][i],v));
  [.6485484105583927,.26368010660603214,.08777148283557507].forEach((v,i)=>near(a.p[0][i],v));
  near(a.loss,1.3330186279603224);
  near(output(a.book.result.at(-1)),a.loss);
  assert.ok(b.p[0][1]>b.p[0][0] && b.loss<a.loss);
});

test('極端 logits 仍可用 LogSoftmax 得到有限損失，整列平移不改 CE',()=>{
  const extreme=classify([[1000,-1000,0],[4,4,4]],[1,0]);
  near(extreme.loss,(2000+Math.log(3))/2);
  near(classify([[101.2,100.3,99.2]],[1]).loss,1.3330186279603224);
});
