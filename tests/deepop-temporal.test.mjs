import test from 'node:test';
import assert from 'node:assert/strict';
import { temporal } from '../docs/deepop-research/assets/temporal.js';
import { events } from '../docs/deepop-research/assets/story.js';

const hidden = [
  [1,0,1,0], [0,1,0,1], [1,-1,0,1], [1,1,0,0],
  [0,-1,1,1], [0,1,-1,1], [0,1,1,0],
];
const close = (actual,expected) => assert.ok(Math.abs(actual-expected)<1e-10, actual+' ≠ '+expected);
const total = row => row.reduce((a,b)=>a+b,0);

test('七種角色各自歸一化，離線編碼器能用後段線索理解前段', () => {
  const {roles} = temporal(hidden, events);
  assert.equal(roles.length,7);
  for (const row of roles) {
    assert.equal(row.length,7);
    assert.ok(row.every(p=>p>0 && p<1));
    close(total(row),1);
  }
  const changed = hidden.with(6,[0,-1,0,-1]);
  assert.notDeepEqual(temporal(changed, events).roles[0],roles[0]);
  assert.deepEqual(temporal(hidden, events).roles,roles);
});

test('邊界偏移各限一秒，E03 看見原片上的 194 至 199 秒', () => {
  const {book,bounds} = temporal(hidden,events);
  assert.equal(bounds.length,7);
  for (const [start,end,saliency] of bounds) {
    assert.ok(Math.abs(start)<=1 && Math.abs(end)<=1);
    assert.ok(saliency>0 && saliency<1);
  }
  const time = book.feature.find(line=>line.items[0][0]==='原片秒數');
  assert.deepEqual(time.items[0][1][2],[194,199,5]);
  time.items.at(-1)[1][2].forEach((value,j)=>close(value,[194/520,199/520,5/520][j]));
  const later = events.with(2,{...events[2],start:195,end:200});
  assert.notDeepEqual(temporal(hidden,later).bounds[2],bounds[2]);
});

test('相容性遮罩只留合法後繼，E07 終止，E03 兩個選項各有一條四十秒路徑', () => {
  const {probs,scores,routes} = temporal(hidden,events);
  assert.equal(probs.length,7);
  const legal = [[1],[2],[3,4],[5],[5],[6],[]];
  for (const [i,row] of probs.entries()) {
    assert.equal(row.length,7);
    close(total(row), i===6 ? 0 : 1);
    row.forEach((p,j)=>{
      if (legal[i].includes(j)) {
        assert.ok(Number.isFinite(scores[i][j]));
        assert.ok(p>0);
      } else {
        assert.equal(scores[i][j],-Infinity);
        assert.equal(p,0);
      }
    });
  }
  close(probs[2][3],1/(1+Math.exp(scores[2][4]-scores[2][3])));
  assert.deepEqual(routes, [
    ['E01','E02','E03','E05','E06','E07'],
    ['E01','E02','E03','E04','E06','E07'],
  ]);
  const overBudget = events.with(4,{...events[4],end:311});
  assert.deepEqual(temporal(hidden,overBudget).routes,[routes[1]]);
});

test('搜尋後的剪輯表按 A、B 排列，列出總長與整條路徑的機率', () => {
  const {book,probs} = temporal(hidden,events);
  const cut = book.search.at(-1).items.filter(Array.isArray);
  assert.deepEqual(cut[0][1], [[1,2,3,5,6,7],[1,2,3,4,6,7]]);
  assert.deepEqual(cut[1][1], [[40],[40]]);
  assert.deepEqual(cut[2][1], [[probs[2][4]],[probs[2][3]]]);
});
