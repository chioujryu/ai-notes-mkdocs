import test from 'node:test';
import assert from 'node:assert/strict';
import {forward as bce, binaryLoss} from '../docs/foundations/losses/bce-loss/model.js';
import {forward as focal} from '../docs/foundations/losses/focal-loss/model.js';
import {forward as segment, overlap} from '../docs/foundations/losses/dice-iou-loss/model.js';
import {forward as delivery, huber} from '../docs/foundations/losses/mse_mae-loss/model.js';

const close = (actual, expected) => assert.ok(Math.abs(actual - expected) < 1e-10,
  `${actual} ≠ ${expected}`);

test('同一批交易只改第三筆裝置，BCE 在平均後才四捨五入', () => {
  const a = bce(), b = bce('B');
  a.z.flat().forEach((v, i) => close(v, [2.2, -1.39, -.41][i]));
  assert.deepEqual(a.y, [[1], [0], [1]]);
  assert.deepEqual(a.cost.slice(0, 2), b.cost.slice(0, 2));
  close(a.metrics.BCE, .41550032504139356);
  close(b.metrics.BCE, .20577631640253333);
  close(a.pt[1][0], .8005922431513315);
  close(b.p[2][0], .7483817216070642);
  for (const y of [0, 1]) {
    close(binaryLoss(0, y), Math.LN2);
    close(binaryLoss(1000, y), y ? 0 : 1000);
    close(binaryLoss(-1000, y), y ? 1000 : 0);
  }
});

test('同一次交易可以同時詐欺又遭拒付，兩個標籤分開判斷', () => {
  const {multi} = bce();
  close(multi.z[0][0], 2);
  close(multi.z[0][1], 0);
  close(multi.p[0][0], .8807970779778823);
  close(multi.p[0][1], .5);
  close(multi.mean, .4100375958014589);
});

test('γ 改變難例比重，γ = 0 保留 α 加權，但不再區分難易', () => {
  const a = focal(), b = focal('B');
  assert.deepEqual(a.z, bce().z);
  assert.deepEqual(a.cost, b.cost);
  assert.deepEqual(a.balance, [[.25], [.75], [.25]]);
  close(a.metrics.Focal, .0299685082690879);
  close(b.metrics.Focal, .14094233480448845);
  close(a.share, .9233189725132606);
  close(b.share, .5433747871457955);
  assert.deepEqual(b.factor, [[1], [1], [1]]);
});

test('刮痕往右偏一格，面積保留但交集縮小，兩個 soft loss 都上升', () => {
  const a = segment(), b = segment('B');
  close(a.area, b.area);
  close(a.intersection, 2.8577223804673);
  close(a.metrics['Dice Loss'], .09055685739296004);
  close(a.metrics['IoU Loss'], .16607428516976663);
  close(b.metrics['Dice Loss'], .9547199801035531);
  close(b.metrics['IoU Loss'], .9768347514238473);
  const empty = [[0, 0]], mark = [[1, 0]];
  for (const mask of [empty, mark]) {
    const identical = overlap(mask, mask);
    close(identical.dice, 1);
    close(identical.iou, 1);
  }
  const falseAlarm = overlap(mark, empty);
  close(falseAlarm.dice, .000009999900001);
  close(falseAlarm.iou, .000009999900001);
});

test('只有第三筆延遲十分鐘，Huber 在 ±δ 的兩段銜接', () => {
  const a = delivery(), b = delivery('B');
  assert.deepEqual(a.pred, [[13], [21], [24]]);
  assert.deepEqual(a.pred, b.pred);
  assert.deepEqual(a.errors, [[1], [-2], [0]]);
  assert.deepEqual(b.errors, [[1], [-2], [-10]]);
  close(a.metrics.MSE, 5/3);
  close(a.metrics.MAE, 1);
  close(a.metrics.Huber, 2.5/3);
  close(b.metrics.MSE, 35);
  close(b.metrics.MAE, 13/3);
  close(b.metrics.Huber, 20.5/3);
  for (const sign of [-1, 1]) {
    close(huber(sign*1.5, 2), 1.125);
    close(huber(sign*2, 2), 2);
    close(huber(sign*2.5, 2), 3);
    close(huber(sign*3, 1), 2.5);
  }
});
