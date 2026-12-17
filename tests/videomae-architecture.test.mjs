import test from 'node:test';
import assert from 'node:assert/strict';
import {classification, diagram} from '../docs/video/videomae/architecture.js';

function links(svg) {
  return [...svg.matchAll(/<a\s[^>]*>/g)].map(([tag]) =>
    Object.fromEntries([...tag.matchAll(/([\w-]+)="([^"]+)"/g)].map(m => m.slice(1))));
}

test('架構總圖按教學順序連到各節，切回總圖時標出目前章節', () => {
  const steps = 'story input tube project pos mask encoder bridge join decoder head target loss transfer'.split(' ');
  for (const step of steps) {
    const items = links(diagram(step, 'softmax', 2, true));
    assert.deepEqual(items.map(a => a['data-step']), steps);
    assert.deepEqual(items.filter(a => a['aria-current'] === 'step').map(a => a.href), ['#' + step]);
    for (const a of items) {
      assert.equal(a.href, '#' + a['data-step']);
      assert.ok(a['aria-label'].length);
    }
  }
  const svg = diagram('story');
  for (const item of ['Encoder × 12', 'Decoder × 4', '160 × 768', '1568 × 384', '1408 × 1536', 'MSE']) {
    assert.ok(svg.includes(item), item);
  }
});

test('每一層的注意力、殘差、MLP 皆可依計算順序跳到各自算式', () => {
  const ops = 'ln1 qkv split score softmax mix merge out add1 ln2 fc1 gelu fc2 add2'.split(' ');
  for (const [step, count, size, heads, wide] of [
    ['encoder', 12, '160 × 768', 12, 3072],
    ['decoder', 4, '1568 × 384', 6, 1536]
  ]) {
    for (let n = 1; n <= count; n++) {
      for (const op of ops) {
        const svg = diagram(step, op, n);
        const items = links(svg);
        assert.deepEqual(items.map(a => a['data-op']), ops);
        assert.ok(items.every(a => a.href === '#' + step && a['data-step'] === step && a['aria-label']));
        assert.deepEqual(items.filter(a => a['aria-current'] === 'step').map(a => a['data-op']), [op]);
        for (const value of [n + ' / ' + count, size, heads + ' 頭', '× 64', '÷ 8', wide]) {
          assert.ok(svg.includes(value), String(value));
        }
      }
    }
    assert.equal(links(diagram(step)).find(a => a['aria-current'])['data-op'], 'ln1');
  }
});

test('分類示意圖說明遷移的是編碼器，分類時保留所有時空位置', () => {
  const svg = classification();
  assert.match(svg, /role="img"/);
  for (const term of ['沿用權重', '不遮罩', '1568 × 768', '平均池化', 'LayerNorm', '400 類']) {
    assert.ok(svg.includes(term), term);
  }
  assert.equal(links(svg).length, 0, '示意圖不提供另一條計算路徑');
});

test('側欄和分類圖並存時，各自的箭頭和無障礙標籤仍指向自己的定義', () => {
  const seen = new Set();
  for (const svg of [diagram('input'), diagram('encoder'), diagram('decoder'), classification()]) {
    const ids = [...svg.matchAll(/\sid="([^"]+)"/g)].map(m => m[1]);
    for (const id of ids) {
      assert.ok(!seen.has(id));
      seen.add(id);
    }
    for (const [, ref] of svg.matchAll(/url\(#([^)]+)\)/g)) assert.ok(ids.includes(ref));
    for (const [, ref] of svg.matchAll(/aria-(?:labelledby|describedby)="([^"]+)"/g)) assert.ok(ids.includes(ref));
  }
});
