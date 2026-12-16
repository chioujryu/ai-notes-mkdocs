const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const path=require('node:path');
const url=new URL(process.argv[2]||'http://localhost/');
const pageURL=new URL('vision/tasks/tracknetv5.html',url);
const screenshot=process.env.TRACKNET_SHOTS;
(async()=>{
  const browser=await chromium.launch({channel:process.env.BROWSER_CHANNEL||'chrome',headless:true});
  try {
    for(const [width,height] of [[1440,940],[390,844],[768,1024],[1050,760],[350,750]]) {
      const p=await browser.newPage({viewport:{width,height},isMobile:width<800,hasTouch:width<800});
      if(!process.argv[2]){
        const root=path.resolve(process.env.TRACKNET_SITE||'.venv/tn5-check');
        await p.route('**/*',route=>{
          const target=new URL(route.request().url());
          const file=path.resolve(root,'.'+target.pathname);
          if(target.origin!==url.origin || !file.startsWith(root+path.sep))return route.abort();
          return route.fulfill({path:file});
        });
      }
      const errors=[];
      p.setDefaultTimeout(6500);
      p.on('pageerror',e=>errors.push(e.message));
      p.on('response',r=>{if(r.url().includes('tracknetv5')&&r.status()>=400)errors.push(r.status()+' '+r.url());});
      const snap=async id=>{if(screenshot && [1440,390].includes(width))await p.screenshot({path:screenshot+'/'+width+'-'+id+'.png'});};
      const active=async id=>{
        await p.waitForFunction(key=>document.querySelector('#diagram [aria-current=step]')?.getAttribute('href')==='#'+key,id);
        assert.equal(await p.locator('#diagram [aria-current=step]').count(),1);
        assert.equal(await p.locator('#jump').inputValue(),id);
        assert.equal(await p.evaluate(()=>document.documentElement.scrollWidth),width);
      };
      const reveal=async()=>{if(!await p.locator('#drawing').isVisible()) await p.click('#reveal');};
      await p.goto(pageURL.href,{waitUntil:'load'});
      if(errors.length)throw Error(errors.join(' / '));
      await active('story');
      await snap('story');
      assert.equal(await p.locator('.workbook').count(),22);
      await p.click('#frames button:last-child');
      assert.match(await p.textContent('#frameText'),/133 ms/);
      await reveal();
      await p.click('#diagram a[href="#a-gate"]');
      await active('a-gate');
      await p.click('#a-gate .stepper button:last-child');
      await p.waitForTimeout(150);
      await active('a-gate');
      await snap('gate');
      await reveal();
      await p.click('#diagram [data-line="4"]');
      await p.waitForTimeout(120);
      await active('a-gate');
      assert.equal(await p.locator('#a-gate article').first().getAttribute('data-n'),'4');
      await p.selectOption('#jump','a-decode1');
      await active('a-decode1');
      await reveal();
      await snap('scg');
      await p.click('#mode');
      await p.click('#diagram a[href="#a-decode3"]');
      await active('a-decode3');
      await p.selectOption('#jump','b-attn3');
      await active('b-attn3');
      await reveal();
      await snap('tang');
      await p.click('#mode');
      await p.click('#diagram [data-line="8"]');
      await p.waitForTimeout(120);
      assert.equal(await p.locator('#diagram [aria-current=step]').getAttribute('data-line'),'8');
      await p.selectOption('#precision','8');
      assert.match(await p.locator('#heatB .strip span').first().innerText(),/^0\.\d{8}$/);
      assert.match(await p.locator('#motion title').first().textContent(),/^\(0, 0\)\s+0\.\d{8}$/);
      await active('b-attn3');
      await p.click('#b-attn3 .toggle');
      await p.waitForTimeout(120);
      assert.equal(await p.locator('#b-attn3 article').count(),20);
      await active('b-attn3');
      await p.selectOption('#jump','b-head');
      await p.selectOption('#b-head .controls select','5');
      await reveal();
      await p.click('#diagram [aria-current=step]');
      assert.equal(await p.locator('#b-head article').getAttribute('data-n'),'5');
      await p.selectOption('#jump','result');
      await active('result');
      await snap('result');
      await p.selectOption('#jump','compare');
      await active('compare');
      assert.deepEqual(errors,[]);
      console.log('OK',width,pageURL.href);
      await p.close();
    }
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
