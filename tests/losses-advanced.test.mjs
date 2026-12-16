import {test} from 'node:test';
import assert from 'node:assert/strict';
import {forward as preference, preferenceLoss} from '../docs/foundations/losses/dpo-simpo/model.js';
import {forward as flow} from '../docs/foundations/losses/flow-matching/model.js';
import {forward as gram} from '../docs/foundations/losses/gram-anchoring/model.js';

function near(actual, expected) {
  assert.ok(Math.abs(actual - expected) < 1e-11, `${actual} ≠ ${expected}`);
}

test('同一則退票問題，DPO 累加回答的對數機率，SimPO 分別按 3、2 個 token 平均', () => {
  // Independent check from the products of the token probabilities, including EOS but excluding PAD.
  const run = preference('A');
  near(run.metrics['選中回答 ln P'], -1.308029282862708);
  near(run.metrics['落選回答 ln P'], -3.370191755665125);
  near(run.metrics.DPO, 0.5626643839478694);
  near(run.metrics.SimPO, 0.20174695842247437);
});

test('兩種偏好目標打平時損失為 ln 2，極端差距仍能給出有限值', () => {
  near(preferenceLoss(0), Math.LN2);
  near(preferenceLoss(-1000), 1000);
  near(preferenceLoss(1000), 0);
  near(preferenceLoss(1), 0.31326168751822286);
});

test('只把第一詞的偏好反轉，兩種目標都跨過 ln 2 的分界', () => {
  const a = preference('A'), b = preference('B');
  assert.deepEqual(a.ref, b.ref);
  near(b.metrics.DPO, 0.7546371296710834);
  near(b.metrics.SimPO, 1.9832256882417236);
  for (const key of ['DPO', 'SimPO']) {
    assert.ok(a.metrics[key] < Math.LN2 && b.metrics[key] > Math.LN2);
  }
});

test('資料走向雜訊，固定這對端點時，換時間會改變位置和預測，目標速度不變', () => {
  const a = flow('A'), b = flow('B');
  near(a.mixed[0][0], 0.5);
  near(b.mixed[0][0], -0.1);
  near(a.target[0][0], -1.2);
  near(a.target[1][1], -0.4);
  assert.deepEqual(a.target, b.target);
  near(a.prediction[1][0], a.target[1][0]);
  near(a.metrics.MSE, 0.03);
  near(b.metrics.MSE, 0.11);
});

test('旋轉、縮放區塊特徵時，保留相似關係的學生得到零 Gram loss', () => {
  const run = gram('A');
  near(run.student[0][1], 0.8);
  near(run.student[2][3], 0.6);
  near(run.student[0][3], 0);
  near(run.metrics['Gram loss'], 0);
});

test('把一塊天空錯當車身，三對關係各改變兩格，Gram loss 除以完整的 16 格', () => {
  const run = gram('B');
  near(run.student[0][1], 0);
  near(run.student[1][2], 1);
  near(run.student[3][1], 0.6);
  assert.equal(run.squares.flat().filter(x => x > 1e-11).length, 6);
  near(run.metrics['Gram loss'], 0.25);
});
