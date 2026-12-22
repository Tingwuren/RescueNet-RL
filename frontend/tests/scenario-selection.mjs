import { chromium } from 'playwright';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
const base = process.env.BASE_URL || 'http://127.0.0.1:5173';
const out = fileURLToPath(new URL('../../artifacts/scenario-selection-review',import.meta.url));
await fs.mkdir(out,{recursive:true});
const browser = await chromium.launch({headless:true,executablePath:process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE || undefined,args:['--no-sandbox']});
const page = await browser.newPage({viewport:{width:1920,height:1080},reducedMotion:'reduce'});
page.setDefaultTimeout(60000);
const errors=[];page.on('pageerror',e=>errors.push(e.message));
const types=['暴雨','台风','地震','洪水','泥石流'],levels=['一般','中等','严重','特别严重'];
try {
  for (const route of ['train','device','tester']) {
    await page.goto(`${base}/#/${route}`);
    const prefix=route==='tester'?'.primary-scenario-controls ':'';
    const typeGrid=page.locator(prefix+'.dataset-option-grid--scenario').first();
    const gradeGrid=page.locator(prefix+'.dataset-option-grid--severity').first();
    await typeGrid.locator('button').first().waitFor();
    assert.equal(await typeGrid.locator('button').count(),5);
    assert.equal(await page.getByRole('button',{name:'测试大纲 · 24 用例',exact:true}).count(),0);
    assert.equal(await page.locator('.acceptance-scenario-choice,.training-acceptance-fields,.capability-overview select').count(),0);
    for(const label of types){
      await typeGrid.getByRole('button',{name:new RegExp(`^${label}`)}).click();
      assert.equal(await gradeGrid.locator('button').count(),4,`${route}/${label}`);
      for(const level of levels){
        await gradeGrid.getByRole('button',{name:new RegExp(`^${level}`)}).click();
        assert.ok((await gradeGrid.locator('.dataset-option-card--active').innerText()).startsWith(level));
      }
      if(route==='tester'){
        const expected={台风:['typhoon_residual',1500],洪水:['flood_no_residual',1280],地震:['earthquake_residual',1360],暴雨:['rainstorm_urban_waterlogging',1420],泥石流:['debris_flow_mountain',1320]}[label];
        const summary=await page.getByLabel('当前场景信息',{exact:true}).innerText();
        assert.ok(summary.includes(expected[0]),summary);
        assert.ok(summary.includes(`${expected[1]} 用户`),summary);
        assert.ok(summary.includes('通信制式 5 种'),summary);
      }
    }
    for(const width of [1920,1440,1280]){
      await page.setViewportSize({width,height:1080});
      const geometry=await typeGrid.evaluate(grid=>{
        const bounds=grid.getBoundingClientRect();const cards=[...grid.querySelectorAll('button')].map(el=>el.getBoundingClientRect());
        return {scroll:grid.scrollHeight>grid.clientHeight+1,inside:cards.every(r=>r.left>=bounds.left-1&&r.right<=bounds.right+1&&r.top>=bounds.top-1&&r.bottom<=bounds.bottom+1),sameRow:cards.every(r=>Math.abs(r.top-cards[0].top)<2)};
      });
      assert.equal(geometry.scroll,false);assert.equal(geometry.inside,true);assert.equal(geometry.sameRow,true);
      await page.screenshot({path:path.join(out,`${route}-${width}.png`)});
    }
    await page.setViewportSize({width:1920,height:1080});
    console.log(`Verified ${route}: five visible disaster types, four working grades, no duplicate selector or outline page`);
  }
  assert.deepEqual(errors,[]);
  await fs.writeFile(path.join(out,'verification.json'),JSON.stringify({status:'passed',routes:['train','device','tester'],types,levels,widths:[1920,1440,1280],errors},null,2));
} catch(error){await page.screenshot({path:path.join(out,'failure.png')});throw error;} finally{await browser.close();}
