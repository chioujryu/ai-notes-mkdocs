import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {figure} from '../docs/vision/tasks/assets/tracknetv6/figures.js';

const lesson = 'vision/tasks/tracknetv6.html';
const html = readFileSync('docs/' + lesson, 'utf8');
const ids = Array.from(html.matchAll(/<section id="([^"]+)"/g), m=>m[1]);

test('從 Vision 導覽進入完整的 TrackNetv6 前向流程', () => {
  assert.ok(readFileSync('mkdocs.yml','utf8').includes('TrackNetv6: ' + lesson));
  assert.equal(new Set(ids).size, 24);
  assert.equal(ids[0], 'story');
  assert.equal(ids.at(-1), 'coords');
  for (const id of ids) {
    for (const detail of [true,false]) {
      const links = [...figure(id,detail).matchAll(/<a [^>]+>/g)].map(m=>m[0]);
      assert.equal(links.filter(tag=>tag.includes('aria-current="step"')).length,1);
      assert.ok(links.every(tag=>ids.includes(tag.match(/data-target="([^"]+)"/)[1])));
      assert.ok(links.some(tag=>tag.includes('aria-current="step"') && tag.includes('href="#'+id+'"')));
    }
  }
});
