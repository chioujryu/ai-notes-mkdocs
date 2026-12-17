import test from 'node:test';
import assert from 'node:assert/strict';
import { attention, illustrations } from '../docs/video/videomae/visuals.js';

const meta = {
  frames: Array.from({length: 16}, (_, i) => i * 4 + 8),
  visible: [2,8,11,17,37,40,47,72,83,86,89,95,99,132,142,149,150,154,176,192],
  fps: 30000/1001, errorMax: 4.5
};

test('兩個播放器對齊同一組輸入，遮罩依據實算索引，重建和誤差有明確標示', () => {
  const { film, results } = illustrations(meta);
  const indices = [...film.matchAll(/data-vm-frame="(\d+)"/g)].map(m => Number(m[1]));
  assert.deepEqual(indices, Array.from({length:16}, (_, i) => i));
  for (const x of [80, 96]) {
    assert.equal(film.split(`x="${x}" y="96" width="16" height="16"`).length, 3);
  }
  for (const player of [film, results]) {
    assert.match(player, /type="range" min="0" max="15"/);
    assert.match(player, /<figcaption>/);
    assert.match(player, /aria-label="[^"]+"/);
    assert.equal(player.match(/h16v16h-16z/g).length, 20);
    assert.match(player, /M80 96h16v16h-16z/); // 677
    assert.doesNotMatch(player, /M96 96h16v16h-16z/); // 678
  }
  assert.match(results, /4\.5/);
  assert.match(results, /均值/);
  assert.match(results, /標準差/);
});

test('同一對時空塊對照樣本 6、7 的真實畫面，直到遮罩輸出的列號', () => {
  const {cube, order} = illustrations(meta);
  assert.match(cube, /樣本 6/);
  assert.match(cube, /樣本 7/);
  assert.equal(cube.match(/<image href="\.\/frames\.webp"/g).length, 6);
  assert.match(cube, /viewBox="528 320 16 16"/); // (6, 5) of frame 6
  assert.match(cube, /viewBox="768 320 16 16"/); // (6, 6) of frame 7
  for (const index of [677, 678, 70, 767, 607]) assert.match(order, new RegExp('>' + index + '<'));
  assert.match(order, /160.*607.*767/);
});

test('逐幀重抽與沿時間固定遮罩都留 20 格，只有前者可能露出被遮位置', () => {
  const {contrast} = illustrations(meta);
  const holes = [...contrast.matchAll(/M0 0H224V224H0Z([^"]+)/g)].map(m => m[1]);
  assert.equal(holes.length, 6);
  for (const mask of holes) assert.equal(mask.match(/h16v16h-16z/g).length, 20);
  assert.deepEqual(holes.map(mask => mask.includes('M96 96h16v16h-16z')),
    [true, false, true, false, false, false]);
  assert.equal(new Set(holes.slice(3)).size, 1);
  assert.ok(holes[3].includes('M80 96h16v16h-16z'));
});

test('注意力圖區分不可見的格子與數值接近零的格子，且保留最大值的原始座標', () => {
  const heat = Array.from({length: 8}, () =>
    Array.from({length: 14}, () => Array(14).fill(null)));
  heat[0][0][1] = 0;
  heat[3][6][5] = .75;
  heat[7][3][7] = .25;
  const graphic = attention('encoder', 12, heat);
  assert.equal(graphic.match(/<svg /g).length, 8);
  assert.equal(graphic.match(/<rect /g).length, 3);
  assert.match(graphic, /Encoder 第 12 層/);
  assert.match(graphic, /查詢列 70/);
  assert.match(graphic, /\(3, 6, 5\)/);
  assert.match(graphic, /0\.7500/);
  assert.match(graphic, /灰色/);
  assert.match(graphic, /對數/);
});
