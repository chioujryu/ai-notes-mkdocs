import assert from 'node:assert/strict';
import test from 'node:test';
import * as figures from '../docs/Xbotgo/shot/pitch.js';

function accessible(svg) {
  assert.match(svg, /^<svg [^>]*role="img"[^>]*aria-label="[^"]+"/);
  assert.match(svg, /<title>[^<]+<\/title>/);
  assert.match(svg, /<desc>[^<]+<\/desc>/);
  assert.doesNotMatch(svg, /(?:NaN|undefined|<script|<image)/);
}

test('兩段使用相同球路，三個時間點都能辨識持球方與門前人數', () => {
  for (const [frame, x, y, counts] of [
    [0, 0.525, 0.608, [5, 3]],
    [1, 0.630, 0.570, [7, 2]],
    [2, 0.748, 0.504, [7, 2]]
  ]) {
    for (const [index, variant] of ['A', 'B'].entries()) {
      const svg = figures.pitch(variant, frame);
      accessible(svg);
      assert.ok(svg.includes(index ? '藍隊後衛' : '橘隊前鋒'));
      assert.ok(svg.includes(`門前 ${counts[index]} 人`));
      assert.ok(svg.includes('藍隊球門'));
      const [, cx, cy] = svg.match(/<circle data-ball="" cx="([.\d]+)" cy="([.\d]+)"/).map(Number);
      assert.deepEqual([cx, cy], [x * 360, y * 208].map(v => +v.toFixed(3)));
      if (frame === 1) assert.equal(figures.pitch(variant), svg);
    }
  }
});

test('第六層再次取相鄰三點，累積範圍由 63 點擴至 65 點', () => {
  for (const [layer, samples, range, count, seconds] of [
    [1, '47、48、49', '47–49', 3, 0.25],
    [2, '46、48、50', '45–51', 7, 0.75],
    [3, '44、48、52', '41–55', 15, 1.75],
    [4, '40、48、56', '33–63', 31, 3.75],
    [5, '32、48、64', '17–79', 63, 7.75],
    [6, '47、48、49', '16–80', 65, 8]
  ]) {
    const svg = figures.field(layer);
    accessible(svg);
    assert.ok(svg.includes(samples));
    assert.ok(svg.includes(range));
    assert.ok(svg.includes(`共 ${count} 點`));
    assert.ok(svg.includes(`前後各 ${seconds} 秒`));
  }
});
