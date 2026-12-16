import test from 'node:test';
import assert from 'node:assert/strict';
import {diagram} from '../docs/Xbotgo/shot/architecture.js';

const stem = ['conv', 'bn', 'silu'];
const residual = ['bn1', 'act1', 'window', 'conv3', 'bn2', 'act2', 'conv1', 'add'];
const steps = {
  story:['intro'], dataset:['intro'], model:['intro'],
  input:['align', 'center', 'scale', 'clip'],
  split:['transpose', 'ball', 'scene', 'action', 'motion', 'audio'],
  ball:stem, scene:stem, action:stem, motion:stem, audio:stem,
  merge:['cat'], fusion:['conv'],
  r1:residual, r2:residual, r3:residual, r4:residual, r5:residual, r6:residual,
  head:['bn', 'silu', 'conv', 'bias', 'transpose'],
  scores:['sigmoid', 'peaks', 'time'], summary:['intro']
};

function attrs(tag) {
  return Object.fromEntries([...tag.matchAll(/([\w-]+)="([^"]+)"/g)].map(m => m.slice(1)));
}

function links(svg) {
  return [...svg.matchAll(/<a\s[^>]+>/g)].map(m => attrs(m[0]));
}

test('總圖的連結涵蓋各章，從任何算式切回總圖都會保留步驟', () => {
  const overview = diagram('story', 'intro');
  assert.deepEqual(new Set(links(overview).map(a => a['data-step'])), new Set(Object.keys(steps)));
  for (const [id, ops] of Object.entries(steps)) for (const op of ops) {
    const selected = links(diagram(id, op, true)).filter(a => a['aria-current'] === 'step');
    assert.deepEqual(selected.map(a => [a.href, a['data-step'], a['data-op']]), [['#'+id, id, op]]);
  }
  for (const text of ['RF-DETR', '1 × 96 × 1427', '1 × 160 × 96', '1 × 128 × 96', '1 × 96 × 5']) {
    assert.ok(overview.includes(text), text);
  }
});

test('分圖逐一畫出同章的運算，每次都只標出目前算式，所有節點可跳回內文', () => {
  for (const [id, ops] of Object.entries(steps)) for (const op of ops) {
    const svg = diagram(id, op);
    assert.match(svg, /<title[^>]*>[^<]+<\/title>/);
    assert.match(svg, /<desc[^>]*>[^<]+<\/desc>/);
    const nodes = links(svg);
    for (const a of nodes) {
      assert.equal(a.href, '#'+a['data-step']);
      assert.ok(steps[a['data-step']]?.includes(a['data-op']), a.href+' '+a['data-op']);
      assert.ok(a['aria-label']?.trim());
    }
    const thisLayer = nodes.filter(a => a['data-step'] === id);
    assert.deepEqual(thisLayer.map(a => a['data-op']), ops, id);
    const active = nodes.filter(a => a['aria-current'] === 'step');
    assert.deepEqual(active.map(a => [a['data-step'], a['data-op']]), [[id, op]]);
  }
});

test('五路切片、六層膨脹率、殘差旁路和推論時的 Dropout 都反映在圖上', () => {
  const split = diagram('split', 'transpose');
  for (const [id, lo, hi] of [
    ['ball', 0, 47], ['scene', 48, 815], ['action', 816, 1327],
    ['motion', 1328, 1378], ['audio', 1379, 1426]
  ]) {
    assert.ok(split.includes(lo+'–'+hi), id);
    const projection = diagram(id, 'conv');
    assert.ok(projection.includes('1 × '+(hi-lo+1)+' × 96'), id);
    assert.ok(projection.includes('1 × 32 × 96'), id);
    assert.match(projection, /Dropout1d.*原樣/);
  }
  for (const [i, d] of [1, 2, 4, 8, 16, 1].entries()) {
    const svg = diagram('r'+(i+1), 'window');
    assert.ok(svg.includes('d = '+d+'　'));
    assert.ok(svg.includes('各補 '+d+' 個 0'));
    assert.ok(svg.includes('X + F(X)'));
    assert.match(svg, /Dropout.*原樣/);
  }
});

test('圖上區分逐片統計量的儲存形狀、候選偵測器與五個輸出欄位', () => {
  const input = diagram('input', 'scale');
  for (const name of ['μ', 'σ']) assert.ok(input.includes(name+'　1 × 1427 → 1 × 1 × 1427'));
  assert.match(diagram('story', 'intro'), /<path [^>]*stroke-dasharray=/);
  const ball = diagram('ball', 'conv');
  assert.match(ball, /YOLO26s/);
  assert.match(ball, /RF-DETR/);
  const output = diagram('scores', 'sigmoid');
  assert.match(output, /射門、時間偏移、回傳、撲救、角球/);
  assert.match(output, /偏移.*保留/);
});

test('圖中所有連結都位於畫布內且無相互遮擋', () => {
  for (const [id, ops] of Object.entries(steps)) for (const op of ops) {
    const svg = diagram(id, op);
    const [, width, height] = svg.match(/viewBox="0 0 (\d+) (\d+)"/).map(Number);
    const boxes = [...svg.matchAll(/<a\s[^>]+>\s*<rect [^>]+>/g)].map(m => {
      const {x, y, width, height} = attrs(m[0]);
      return [+x, +y, +x + +width, +y + +height];
    });
    assert.equal(boxes.length, links(svg).length);
    boxes.forEach(([l, t, r, b], i) => {
      assert.ok(l >= 2 && t >= 2 && r <= width-2 && b <= height-2 && r > l && b > t, id);
      for (const [x, y, x2, y2] of boxes.slice(0, i)) {
        assert.ok(l >= x2 || t >= y2 || r <= x || b <= y, id+' '+op);
      }
    });
  }
});
