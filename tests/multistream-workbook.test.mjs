import { test } from 'node:test';
import assert from 'node:assert/strict';
import { unpack, windowView, page, format } from '../docs/vlm/multimodal/multi-stream-tcn/tensors.js';

test('matrix inspector uses the same indices in A and B and supports shared sparse weights', () => {
  const sample = {x:{shape:[1,4,2], v:[1,2,3,4,5,6,7,8], b:[0,2,3,4,5,6,7,10]},
    w:{shape:[2048,1024],nz:[[3,0.25],[2097151,-0.15]]}};
  const {x,w} = unpack(sample,'A');
  const b = unpack(sample,'B');
  assert.equal(x.at(0,3,1),8);
  assert.equal(b.x.at(0,3,1),10);
  assert.equal(w.at(0,3),0.25);
  assert.equal(w.at(1,3),0);
  assert.equal(b.w.at(2047,1023),-0.15);
  assert.equal(page(w,0,2040,1020).values.at(-1).at(-1),-0.15);
  assert.equal(format(1.23e-8,4),'1.2300e-8');
  assert.equal(format(.63125617,4),'0.6313');
  assert.equal(format(.63125617,8),'0.63125617');
});

test('a depthwise window retains its channel and advances two samples per row', () => {
  const {x}=unpack({x:{shape:[1,6,2],v:[1,2,3,4,5,6,7,8,9,10,11,12]}},'A');
  const p = windowView(x,3);
  assert.deepEqual(p.shape,[2,2,3]);
  assert.deepEqual(page(p,1,0,0).values,[[2,4,6],[6,8,10]]);
});
