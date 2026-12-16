import assert from 'node:assert/strict';
import test from 'node:test';
import {figure} from '../docs/vlm/multimodal/multi-stream-tcn/figures.js';

const conv = ['window', 'dw', 'pw', 'bias', 'relu'];
const dense = ['mul', 'bias', 'relu'];
const operations = {
  story: ['start'], input: ['acc', 'gyro', 'audio', 'phone'],
  acc1: conv, acc2: conv, gyro1: conv, gyro2: conv, audio1: conv, audio2: conv,
  pool: ['acc', 'gyro', 'audio'], phone: dense, merge: ['concat'],
  fc1: dense, fc2: dense, head: ['mul', 'bias', 'sigmoid'], scores: ['compare']
};

function links(svg) {
  return [...svg.matchAll(/<a\s([^>]+)>/g)].map(([, attrs]) =>
    Object.fromEntries([...attrs.matchAll(/([\w-]+)="([^"]*)"/g)].map(m => m.slice(1))));
}

test('每個運算在總圖與局部圖都有唯一的目前步驟，連結保留分支與算式', () => {
  for (const [id, ops] of Object.entries(operations)) {
    for (const op of ops) for (const overview of [false, true]) {
      const svg = figure(id, op, overview);
      const anchors = links(svg);
      assert.match(svg, /<title[^>]*>[^<]+<\/title>/);
      assert.match(svg, /<desc[^>]*>[^<]+<\/desc>/);
      for (const a of anchors) {
        assert.equal(a.href, '#' + a['data-target']);
        assert.ok(operations[a['data-target']]?.includes(a['data-op']), a.href);
        assert.ok(a['aria-label']?.trim());
      }
      const current = anchors.filter(a => a['aria-current'] === 'step');
      assert.deepEqual(current.map(a => [a['data-target'], a['data-op']]), [[id, op]]);
    }
  }
});

test('四路總圖可以跳到各章，只有三路時序資料經過兩層卷積與全域池化', () => {
  const overview = figure('story');
  const anchors = links(overview);
  assert.deepEqual(new Set(anchors.map(a => a['data-target'])), new Set(Object.keys(operations)));
  assert.deepEqual(anchors.filter(a => a.href === '#pool').map(a => a['data-op']).sort(),
    ['acc', 'audio', 'gyro']);
  assert.match(overview, /2048/);
  assert.match(overview, /1024/);
  assert.match(overview, /Sigmoid/);
  assert.doesNotMatch(overview, /Softmax/i);
});

test('展開各卷積層可核對有效卷積長度與權重尺寸', () => {
  for (const stream of ['acc', 'gyro', 'audio']) {
    const sound = stream === 'audio';
    let n = sound ? 420 : 800;
    let c = sound ? 13 : 3;
    for (const layer of [1, 2]) {
      const k = (sound ? [8, 6] : [64, 32])[layer - 1];
      const out = Math.floor((n - k) / 2) + 1;
      const features = 32 * layer;
      const svg = figure(stream + layer, 'dw');
      for (const shape of [`${n} × ${c}`, `${out} × ${k}`, `${c} × ${features}`, `${out} × ${features}`]) {
        assert.ok(svg.includes(shape), stream + layer + ' ' + shape);
      }
      n = out;
      c = features;
    }
  }
});

test('所有可點的矩形都在圖內，沒有互相遮住', () => {
  for (const id of Object.keys(operations)) {
    const svg = figure(id);
    const [, w, h] = svg.match(/viewBox="0 0 (\d+) (\d+)"/).map(Number);
    const boxes = [...svg.matchAll(/<rect class="outline" ([^>]+)>/g)].map(([, attrs]) =>
      Object.fromEntries([...attrs.matchAll(/(?:^|\s)(x|y|width|height)="([.\d]+)"/g)].map(m => [m[1], +m[2]])));
    assert.equal(boxes.length, links(svg).length);
    boxes.forEach(({x, y, width, height}, index) => {
      assert.ok(x >= 2 && y >= 2 && x + width <= w - 2 && y + height <= h - 2, id);
      for (const b of boxes.slice(0, index)) {
        assert.ok(x >= b.x + b.width || y >= b.y + b.height ||
          x + width <= b.x || y + height <= b.y, id);
      }
    });
  }
});
