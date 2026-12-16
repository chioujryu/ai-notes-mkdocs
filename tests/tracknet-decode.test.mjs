import test from 'node:test';
import assert from 'node:assert/strict';
import {decode} from '../docs/vision/tasks/assets/tracknetv5/decode.js';

test('NYCU 直接比較機率，Tang 先捨去 255 倍機率的小數', () => {
  const map = [[0, 0.5, 0.501, 128/255, 1]];
  assert.deepEqual(decode(map, 'a').mask, [[0, 0, 1, 1, 1]]);
  assert.deepEqual(decode(map, 'b').mask, [[0, 0, 0, 1, 1]]);
});

test('兩種版本在沒有前景時都回傳 null，保留該幀的說明', () => {
  for (const version of ['a','b']) {
    const {point,lines} = decode([[0,.2],[.5,0]],version);
    assert.equal(point,null);
    assert.match(lines.at(-1).rule,/沒有/);
  }
});

// 四個格子組成 2×2 方塊，另三個格子沿對角相連，外接框為 3×3。
const candidates = [
  [1,1,0,0,0,0,0],
  [1,1,0,0,1,0,0],
  [0,0,0,0,0,1,0],
  [0,0,0,0,0,0,1]
];

test('NYCU 按外接框面積選區域，座標取整前加的是寬高的一半', () => {
  assert.deepEqual(decode(candidates,'a').point,[5,2]);
  assert.deepEqual(decode([[1,1],[1,1]],'a').point,[1,1]);
});

test('Tang 取最大外輪廓，2×2 亮區的輪廓面積是 1，質心在兩格之間', () => {
  const {point, lines} = decode(candidates,'b');
  assert.deepEqual(point,[0,0]);
  const read = name=>lines.flatMap(l=>l.items).find(item=>item[0]===name)[1];
  assert.deepEqual(read('m00、m10、m01'),[[1,.5,.5]]);
  assert.deepEqual(read('質心'),[[.5,.5]]);
});

test('單點與細線沒有面積，Tang 不做除法，NYCU 仍可取外接框中心', () => {
  for (const map of [[[0,1]], [[0,1,1,1]]]) {
    const {point,lines} = decode(map,'b');
    assert.equal(point,null);
    assert.match(lines.at(-1).rule,/面積為 0/);
  }
  assert.deepEqual(decode([[0,1]],'a').point,[1,0]);
  assert.deepEqual(decode([[0,1,1,1]],'a').point,[2,0]);
});

test('非矩形逐邊可驗算，細尾會拉動像素平均，卻不增加輪廓面積', () => {
  // 2×2 方塊右邊多半個單位正方形，再往右的線段會原路折返。
  // 像素平均是 (3, 2.25)，輪廓質心是 (1 + 7/9, 2 + 4/9)。
  const map = [
    [0,0,0,0,0,0,0,0],
    [0,0,0,0,0,0,0,0],
    [0,1,1,1,1,1,1,0],
    [0,1,1,0,0,0,0,0],
    [0,0,0,0,0,0,0,0],
    [0,0,0,0,0,0,0,0],
    [0,0,0,0,0,0,0,0],
    [0,0,0,0,0,0,0,0]
  ];
  const {point,lines} = decode(map,'b');
  assert.deepEqual(point,[1,2]);
  const read = name=>lines.flatMap(l=>l.items).find(item=>item[0]===name)[1];
  assert.deepEqual(read('m00、m10、m01'),[[1.5,8/3,11/3]]);
  assert.deepEqual(read('各欄總和'),[[3,16,22]]);
  assert.deepEqual(read('各邊起點與終點')[0],[1,2,2,2]);
  assert.deepEqual(read('各邊起點與終點').at(-1),[1,3,1,2]);
});
