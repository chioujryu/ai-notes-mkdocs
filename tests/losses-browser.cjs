// Run with Playwright and Chrome after mkdocs build. Pass either a build directory or a Pages URL.
const assert=require('node:assert/strict');
const {readFile, mkdir}=require('node:fs/promises');
const path=require('node:path');
const http=require('node:http');
const {chromium}=require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const {courses}=require('../docs/foundations/losses/assets/courses.js');
const target=process.argv[2] || 'site';
const shots=process.env.LOSS_SCREENSHOTS;
const sizes=[[1440,960],[820,1050],[390,844]];

async function preview(folder) {
  const dir=path.resolve(folder);
  const prefix='/ai-notes-mkdocs/';
  const types={'.html':'text/html; charset=utf-8','.js':'text/javascript','.css':'text/css','.json':'application/json','.svg':'image/svg+xml'};
  const server=http.createServer(async(req,res)=>{
    const url=new URL(req.url,'http://localhost').pathname;
    const file=path.resolve(dir,decodeURIComponent(url.slice(prefix.length))+(url.endsWith('/')?'index.html':''));
    if(!url.startsWith(prefix) || !file.startsWith(dir+path.sep))return res.writeHead(404).end();
    try{
      const body=await readFile(file);
      res.writeHead(200,{'Content-Type':types[path.extname(file)]||'application/octet-stream'}).end(body);
    }catch{res.writeHead(404).end();}
  });
  await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
  return {url:'http://127.0.0.1:'+server.address().port+prefix,close:()=>server.close()};
}

async function entryPoints(page,base){
  const response=await page.goto(base,{waitUntil:'domcontentloaded'});
  assert.equal(response.status(),200);
  const nav=await page.locator('nav a[href*="foundations/losses/"]').evaluateAll(nodes=>nodes.map(n=>n.href));
  const overview=new URL('foundations/',base).href;
  assert.ok(await page.locator('nav a[href="foundations/"]').count());
  await page.goto(overview,{waitUntil:'domcontentloaded'});
  const articles=await page.locator('article a[href*="losses/"]').evaluateAll(nodes=>nodes.map(n=>n.href));
  const search=await page.request.get(new URL('search/search_index.json',base).href);
  const {docs}=await search.json();
  return courses.map(([slug,title])=>{
    const expected=new URL('losses/'+slug+'/',overview).href;
    assert.ok(nav.includes(expected) && articles.includes(expected),'Missing link to '+slug);
    assert.ok(docs.some(d=>d.location.startsWith('foundations/#') && d.title.includes(title)),title);
    return {slug,href:nav.find(url=>url===expected)};
  });
}

async function exercise(page,{slug,href},width) {
  const response=await page.goto(href,{waitUntil:'domcontentloaded'});
  assert.equal(response.status(),200,href);
  await page.waitForSelector('body[data-ready="true"]');
  const shot=async name=>{
    if(shots && width!==820)await page.screenshot({path:path.join(shots,slug+'-'+width+'-'+name+'.png')});
  };
  const check=async id=>{
    const layout=await page.evaluate(()=>({
      active:[...document.querySelectorAll('#diagram [aria-current="step"]')].map(a=>a.getAttribute('href')),
      jump:document.getElementById('jump').value, width:document.documentElement.scrollWidth,
    }));
    assert.deepEqual(layout,{active:['#'+id],jump:id,width},slug+' '+width+' '+id+': '+JSON.stringify(layout));
  };
  const ids=await page.locator('main section').evaluateAll(nodes=>nodes.map(n=>n.id));
  assert.equal(await page.locator('#diagram a').count(),ids.length);
  await check('story');
  await shot('story');
  if(width===390){
    const zoom=page.locator('#story .enlarge').first();
    await zoom.click();
    assert.ok(await page.locator('#story .plot').first().evaluate(el=>el.scrollWidth>el.clientWidth));
    await zoom.click();
    await check('story');
  }
  const initial=await page.locator('[data-calc]').allTextContents();
  await page.click('[data-case=B]');
  assert.notDeepEqual(await page.locator('[data-calc]').allTextContents(),initial);
  await page.click('#next');
  await check(ids[1]);
  const four=await page.locator('[data-calc]').allTextContents();
  await page.selectOption('#digits','8');
  const eight=await page.locator('[data-calc]').allTextContents();
  assert.notDeepEqual(four,eight);
  assert.match(eight.join(' '),/\.\d{8}/);
  await check(ids[1]);
  await page.click('#expand');
  assert.ok(await page.locator('details[data-preview][open]').count());
  assert.equal(await page.locator('details[data-preview]:not([open])').count(),0);
  await check(ids[1]);
  if(slug==='cross-entropy'){
    await page.locator('.calculation').first().evaluate(el=>el.scrollIntoView({block:'center'}));
    await shot('numbers');
  }
  await page.click('#expand');
  await page.click('#back');
  await check('story');
  await page.selectOption('#jump',ids.at(-1));
  await check(ids.at(-1));
  if(width<=900){
    await page.click('#reveal');
    if(slug==='dpo-simpo')await shot('diagram');
    await page.keyboard.press('Escape');
    assert.ok(!await page.isVisible('#drawing'));
    await page.click('#reveal');
    await page.locator('#diagram a').last().focus();
    await page.keyboard.press('Tab');
    assert.ok(!await page.isVisible('#drawing'),'Tab 應可離開架構圖');
    await page.click('#reveal');
  }
  await page.locator('#diagram a').nth(2).click();
  await check(ids[2]);
  assert.equal(await page.evaluate(()=>document.activeElement.id),ids[2]);
  if(width<=900)assert.ok(!await page.isVisible('#drawing'));
  await page.click('[data-case=A]');
  await page.selectOption('#digits','4');
  await check(ids[2]);
  assert.deepEqual(await page.locator('[data-calc]').allTextContents(),initial);
  if(width>900){
    await page.locator('#diagram a').nth(1).focus();
    await page.keyboard.press('Enter');
    await check(ids[1]);
  }
  for (const id of ids){
    await page.evaluate(async id=>{
      document.getElementById(id).scrollIntoView();
      await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));
    },id);
    await check(id);
  }
  const links=await page.locator('main a,nav a').evaluateAll(nodes=>nodes.map(n=>n.href));
  for(const url of links.filter(u=>u.startsWith(href.split('foundations/')[0]))){
    const local=new URL(url);
    if(local.hash)assert.ok(await page.locator(local.hash).count(),url);
    else assert.ok(local.pathname.endsWith('/foundations/') || local.pathname.endsWith('/ai-notes-mkdocs/') ||
      courses.some(([id])=>local.pathname.endsWith('/foundations/losses/'+id+'/')),url);
  }
  console.log(width,slug,ids.length+' steps',await page.locator('.calculation').count()+' calculations');
}

(async()=>{
  const server=/^https?:/.test(target)?{url:target,close(){}}:await preview(target);
  let browser;
  try{
    if(shots)await mkdir(shots,{recursive:true});
    browser=await chromium.launch({channel:process.env.BROWSER_CHANNEL||'chrome',headless:true});
    const context=await browser.newContext();
    const home=await context.newPage();
    // Material may include third-party analytics and fonts not used by the lessons.
    await home.route('**/*',r=>r.request().url().startsWith(server.url)?r.continue():r.abort());
    const pages=await entryPoints(home,server.url);
    await home.close();
    // Background tabs can throttle scroll and animation-frame events.
    for(const [width,height] of sizes){
      const page=await context.newPage();
      await page.setViewportSize({width,height});
      page.setDefaultTimeout(9000);
      const errors=[];
      page.on('pageerror',e=>errors.push(e.message));
      page.on('console',e=>{if(e.type()==='error' && !e.text().includes('favicon'))errors.push(e.text());});
      page.on('response',r=>{if(r.status()>=400 && !r.url().endsWith('.ico'))errors.push(r.status()+' '+r.url());});
      for(const entry of pages){
        await exercise(page,entry,width);
        assert.deepEqual(errors,[],entry.slug+' '+errors.join(', '));
      }
      if(width===1440) {
        await page.setViewportSize({width:2560,height:1600});
        await page.goto(pages[3].href,{waitUntil:'domcontentloaded'});
        await page.selectOption('#jump','iou');
        await page.click('#next');
        assert.equal(await page.inputValue('#jump'),'result');
        assert.ok(await page.isDisabled('#next'));
      }
      await page.close();
    }
  }finally{
    await browser?.close();
    server.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1;});
