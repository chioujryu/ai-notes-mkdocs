import assert from 'node:assert/strict';
import test from 'node:test';
import {readFileSync} from 'node:fs';
import * as shot from '../docs/Xbotgo/shot/events.js';

const defaults = {threshold: 0.5, gap: 2, correct: true};
function sequence(...peaks) {
  const rows = Array.from({length: 96}, () => [0.1, 0, 0.99, 0.02, 0.03]);
  for (const [i, p, delta = 0] of peaks) rows[i] = [p, delta, 0.02, 0.02, 0.03];
  return rows;
}

test('按射門分數先做間距抑制，再比門檻；等於最小間隔或等於門檻都能保留', () => {
  const scores = sequence([0, 0.6], [7, 0.4], [15, 0.5], [23, 0.7], [41, 0.8], [44, 0.9], [95, 0.49]);
  const peaks = shot.events(scores, defaults);
  assert.deepEqual(peaks.map(({i, status}) => [i, status]), [
    [44, 'keep'], [41, 'distance'], [23, 'keep'], [0, 'keep'], [15, 'keep'],
    [95, 'threshold'], [7, 'distance']
  ]);
});

test('同高連成一峰，偶數寬取偏左中點；偏移裁切不改變篩選結果', () => {
  const scores = sequence([0, 0.95, -1], [20, 0.8, 2], [21, 0.8], [28, 0.7, -2], [95, 0.6, 1]);
  const corrected = shot.events(scores, defaults);
  assert.deepEqual(corrected.map(({i, time, status}) => [i, time, status]), [
    [0, 0, 'keep'], [20, 5.75, 'keep'], [28, 6.25, 'keep'], [95, 23.75, 'keep']
  ]);
  const raw = shot.events(scores, {...defaults, correct: false});
  assert.deepEqual(raw.map(({time}) => time), [0, 5, 7, 23.75]);
  assert.equal(raw[1].delta, 2);
});

test('教學分數重現 A 的兩個強峰與 B 的零次保留，圖例和結果同步切換', () => {
  const {scores} = JSON.parse(readFileSync(new URL('../docs/Xbotgo/shot/data/head.json', import.meta.url)));
  const [a, b] = [scores.v, scores.b].map(flat =>
    Array.from({length: 96}, (_, i) => flat.slice(i * 5, i * 5 + 5)));
  const format = n => n.toFixed(4);
  const intro = shot.renderEvents(a, b, 'A', defaults, format);
  assert.match(intro.plot, /<svg [^>]*role="img"/);
  assert.ok(intro.plot.includes(format(a[48][0])));
  for (const label of ['A 射門', 'B 回傳', '門檻 0.50', 'A 的高點']) assert.ok(intro.plot.includes(label));
  assert.match(intro.verdict, /保留 1 次射門/);
  assert.ok(intro.verdict.includes(format(12 + a[48][1])));
  assert.match(intro.verdict, /間隔太短/);
  const short = shot.renderEvents(a, b, 'A', {...defaults, gap: 0.5, correct: false}, format);
  assert.match(short.verdict, /保留 2 次射門/);
  assert.ok(short.verdict.includes('13.0000'));
  const backpass = shot.renderEvents(a, b, 'B', defaults, format);
  assert.match(backpass.plot, /B 的高點/);
  assert.match(backpass.verdict, /保留 0 次射門/);
  assert.match(backpass.verdict, /低於門檻/);
});
