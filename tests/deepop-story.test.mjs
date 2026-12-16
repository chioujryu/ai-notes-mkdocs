import assert from 'node:assert/strict';
import test from 'node:test';
import {events, route} from '../docs/deepop-research/assets/story.js';

test('原片與播放各有自己的時間軸，兩條路都在 14 秒分支、22 秒合流', () => {
  assert.deepEqual(events.map(e => [e.id, e.start, e.end]), [
    ['E01',18,23], ['E02',42,46], ['E03',194,199], ['E04',200,208],
    ['E05',302,310], ['E06',400,412], ['E07',432,438],
  ]);
  for (const choice of ['A','B']) {
    const clips = route(choice);
    assert.deepEqual(clips.map(e => e.id), ['E01','E02','E03',choice === 'A' ? 'E05' : 'E04','E06','E07']);
    assert.deepEqual(clips.map(e => [e.from,e.to]), [[0,5],[5,9],[9,14],[14,22],[22,34],[34,40]]);
    for (const clip of clips) assert.equal(clip.end - clip.start, clip.to - clip.from);
  }
  assert.throws(() => route('C'), RangeError);
});
