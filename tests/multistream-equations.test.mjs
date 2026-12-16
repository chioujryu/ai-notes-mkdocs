import {test} from 'node:test';
import assert from 'node:assert/strict';
import {work,operations} from '../docs/vlm/multimodal/multi-stream-tcn/workbook.js';
import {value} from '../docs/vlm/multimodal/multi-stream-tcn/tensors.js';

test('a selected product displays every non-zero input it needs, including the last row of W',()=>{
  const raw = {
    merge:{x:{shape:[1,6],v:[2,3,4,5,6,7]}},
    fc1:{w:{shape:[6,2],nz:[[0,1],[11,2]]},m:{shape:[1,2],v:[2,14]}}
  };
  const {line}=work('fc1','mul',raw,'A');
  const [x,dot,w,eq,m]=line;
  assert.equal(dot,'·');
  assert.equal(eq,'=');
  assert.deepEqual(x.cols,[0,5]);
  assert.deepEqual(w.rows,x.cols);
  assert.equal(value(m.tensor,0,0,1),14);
  assert.equal(operations('acc2').length,5);
});
