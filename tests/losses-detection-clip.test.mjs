import test from 'node:test';
import assert from 'node:assert/strict';
import * as detection from '../docs/foundations/losses/ciou-dfl/model.js';
import * as retrieval from '../docs/foundations/losses/clip-siglip/model.js';

const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-9, `${a} ≠ ${b}`);
const row = (a, b) => {
  assert.equal(a.length, b.length);
  a.forEach((n, i) => near(n, b[i]));
};

test('傳送帶的兩種左邊分佈解出同一個框，DFL 卻能指出哪一個離標籤更遠', () => {
  const a = detection.forward(), b = detection.forward('B');
  row(a.p[0], [2/16, 10/16, 2/16, 2/16]);
  row(b.p[0], [8/16, 1/16, 2/16, 5/16]);
  assert.deepEqual(a.p.slice(1), b.p.slice(1));
  for (const run of [a, b]) {
    row(run.pred, [308, 216, 348, 276]);
    row(run.truth, [308, 232, 364, 272]);
    near(run.metrics.IoU, 1600 / 3040);
    near(run.metrics['CIoU loss'], 0.49391489031055574);
    near(run.metrics['定位損失'], 0.49391489031055574 + 0.25 * run.metrics.DFL);
  }
  near(a.metrics.DFL, 1.4237369030899454);
  near(b.metrics.DFL, 1.855471608026329);
});

test('完全重合時 CIoU loss 為零，互不相交時仍分得出距離', () => {
  const a = [1, 1, 3, 3];
  assert.deepEqual(detection.completeIoU(a, a), {iou: 1, loss: 0});
  const nearMiss = detection.completeIoU([4, 1, 6, 3], a);
  const farMiss = detection.completeIoU([8, 1, 10, 3], a);
  near(nearMiss.iou, 0);
  near(nearMiss.loss, 1 + 9 / 29);
  assert.ok(farMiss.loss > nearMiss.loss);
});

test('DFL 標註保留整數、小數及最後一格，輸入超過支援範圍要指出錯誤', () => {
  row(detection.encodeTarget(0, 4), [1, 0, 0, 0]);
  row(detection.encodeTarget(1.25, 4), [0, 0.75, 0.25, 0]);
  row(detection.encodeTarget(3, 4), [0, 0, 0, 1]);
  assert.throws(() => detection.encodeTarget(3.25, 4), RangeError);
});

test('鞋子文案少了顏色，藍鞋原始分數上升，文字找圖的正解機率反而下滑', () => {
  const a = retrieval.forward(), b = retrieval.forward('B');
  row(a.z.flat(), [4, 0, 0, 2.4, 3.2, 1.92, 0, 0, 3.2]);
  row(b.z.flat(), [4, 48/13, 0, 2.4, 224/65, 1.92, 0, 0, 3.2]);
  near(a.t2i.p[1][1], 0.924620833929442);
  near(b.t2i.p[1][1], 0.4327197934524752);
  near(a.i2t.mean, 0.2203152308644424);
  near(a.t2i.mean, 0.18470604464176232);
  near(a.metrics.CLIP, 0.20251063775310235);
  near(b.metrics.CLIP, 0.4005986311999821);
  near(a.metrics.SigLIP, 0.9093890698694893);
  near(b.metrics.SigLIP, 1.4702324657813657);
  near(a.pairs[0][0], b.pairs[0][0]);
  assert.ok(a.i2t.p[0][0] > b.i2t.p[0][0]);
});

test('同分時 InfoNCE 等於 ln N，極端分數也不會產生無窮大', () => {
  near(retrieval.infoNCE([[7,7],[7,7]]).mean, Math.log(2));
  const hard = [[-1000,1000],[1000,-1000]];
  near(retrieval.infoNCE(hard).mean, 2000);
  row(retrieval.sigmoidPairs(hard, 0).flat(), [1000,1000,1000,1000]);
  near(retrieval.infoNCE([[13]]).mean, 0);
  near(retrieval.sigmoidPairs([[0]], 0)[0][0], Math.log(2));
});

test('兩課的圖說跟著 A、B 改變，能找到造成差異的刻度或文案', () => {
  const show = (model, key, variant) => model.visual(key,model.forward(variant),n => n.toFixed(4));
  assert.match(show(detection, 'bars', 'A'), /10\/16/);
  assert.match(show(detection, 'bars', 'B'), /1\/16/);
  assert.match(show(retrieval, 'opening', 'A'), /藍色跑鞋/);
  assert.match(show(retrieval, 'opening', 'B'), /輕量跑鞋/);
  assert.match(show(retrieval, 'heat', 'B'), /0\.4327/);
});

test('講義展示的矩陣乘法能逐格驗算，最末行和比較表使用同一個結果', () => {
  for (const variant of ['A', 'B']) {
    const box = detection.forward(variant), search = retrieval.forward(variant);
    for (const {book, metrics} of [box, search]) {
      const products = Object.values(book).flat().filter(line => line.items[1] === '·');
      assert.equal(products.length, book === box.book ? 5 : 3);
      for (const {items} of products) {
        const [[,left], , [,right], , [,output]] = items;
        assert.equal(left[0].length, right.length);
        assert.equal(output.length, left.length);
        output.forEach((r,i) => {
          assert.equal(r.length, right[0].length);
          r.forEach((value,j) => near(value, right.reduce((s,col,k) => s + left[i][k]*col[j],0)));
        });
      }
      for (const {items} of book.result) {
        const [label, value] = items.at(-1);
        near(value, metrics[label]);
      }
    }
  }
});
