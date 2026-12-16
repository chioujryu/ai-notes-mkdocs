import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {figure} from '../docs/deepop-research/assets/figures.js';
import {stepsFor} from '../docs/deepop-research/assets/workbook.js';
import {forward, features, verifiedPlan} from '../docs/deepop-research/assets/model.js';
import {events, route} from '../docs/deepop-research/assets/story.js';
import {temporal} from '../docs/deepop-research/assets/temporal.js';
const path='deepop-research/qwen3.5-interactive-story.html';
const html=readFileSync('docs/'+path,'utf8');
test('Deepop Research 導覽與收據篇雙向互連',()=>{
  const nav=readFileSync('mkdocs.yml','utf8').replaceAll('\r','');
  assert.ok(nav.includes('Deepop Research:\n      - Qwen3.5 互動故事剪輯: '+path));
  assert.ok(readFileSync('docs/llm/models/qwen3.5.html','utf8').includes('../../'+path));
  assert.ok(html.includes('../llm/models/qwen3.5.html'));
  assert.ok(!html.includes('DeepOP'));
});
test('內文章節、圖上錨點與各組推導能彼此導覽',()=>{
  const sections=[...html.matchAll(/<section id="(.*?)"[^>]*>/g)];
  const ids=sections.map(m=>m[1]);
  assert.equal(ids.length,25);
  for(const [tag,key] of sections){
    const graph=figure(tag.match(/data-fig="(.*?)"/)?.[1]||'overview',key);
    assert.equal((graph.match(/aria-current="step"/g)||[]).length,1,key);
    for(const [,href] of graph.matchAll(/href="#(.*?)"/g))assert.ok(ids.includes(href));
  }
  const t=temporal(features(),events);
  const e=forward('4B');
  for(const [index,branch] of ['A','B'].entries()){
    assert.deepEqual(t.routes[index],route(branch).map(r=>r.id));
    const p=verifiedPlan(e.token,branch);
    assert.equal(p.record.shop,null);
    assert.deepEqual(p.record.refs,['S31','frame@197000']);
    assert.equal('E0'+p.token,t.routes[index][3]);
    for(const [,key] of html.matchAll(/data-calc="(.*?)"/g)){
      const groups=stepsFor(key,e,p,t);
      assert.ok(groups.length,key);
      for(const g of groups) assert.ok(g.lines.length>0,g.title);
      if(key==='planner'||key==='clip'){
        assert.equal(groups.filter(g=>g.key==='ffn').length,32);
        assert.equal(groups.filter(g=>g.key==='vit').length,key==='clip'?24:27);
      }
    }
  }
});
test('4B 的分數沒有通過字幕與畫面核對就不能交給 9B',()=>{
  assert.throws(()=>verifiedPlan('8','A'),/S31/);
});
