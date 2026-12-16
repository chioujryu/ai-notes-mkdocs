import test from 'node:test';
import assert from 'node:assert/strict';
import {rally} from '../docs/vision/tasks/assets/tracknetv5/rally.js';

test('同一格只在第三幀變亮，白線位置固定',()=>{
  const {frames,background}=rally();
  assert.equal(frames.length,5);
  assert.deepEqual(frames.map(f=>f[3][3]), [
    [85,136,85],[85,136,85],[153,187,153],[85,136,85],[85,136,85]
  ]);
  for(const frame of frames) {
    assert.deepEqual(frame[7],background[7]);
    assert.equal(frame.flat().filter(([r,g,b],i)=>r!==background.flat()[i][0]).length,4);
  }
});
