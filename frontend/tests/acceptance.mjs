/** Browser regression against the running Vue + FastAPI application.
 * BASE_URL=http://127.0.0.1:5173 npm run test:acceptance
 * Optional: PLAYWRIGHT_CHROMIUM_EXECUTABLE=/path/to/chrome
 * Artifacts: ../artifacts/acceptance_e2e/<timestamp>/
 */
import { chromium } from 'playwright';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
const base = process.env.BASE_URL || 'http://127.0.0.1:5173';
const resumeFrom = process.env.E2E_RESUME_FROM;
const output = resumeFrom ? path.resolve(resumeFrom) : path.resolve('../artifacts/acceptance_e2e', new Date().toISOString().replace(/[:.]/g, '-'));
await fs.mkdir(output, { recursive: true });
const browser = await chromium.launch({ headless: true, executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE || undefined, args: ['--no-sandbox'] });
const page = await browser.newPage({ viewport: { width: 1920, height: 1080 }, reducedMotion: 'reduce' });
page.setDefaultTimeout(90000);
const errors = [], records = [];
page.on('pageerror', error => errors.push(error.message));
const scenes = [['typhoon_residual','台风'], ['flood_no_residual','洪水'], ['earthquake_residual','地震'], ['rainstorm_urban_waterlogging','暴雨'], ['debris_flow_mountain','泥石流']];
const button = name => page.getByRole('button', { name, exact: true });
const goto = async route => { await page.goto(`${base}/#/${route}`); };
const saveDownload = async (name, filename) => {
  const pending = page.waitForEvent('download');
  const [, download] = await Promise.all([button(name).click(), pending]);
  const target = path.join(output, filename || download.suggestedFilename());
  await download.saveAs(target);
  return JSON.parse(await fs.readFile(target, 'utf8'));
};
async function selectScene(name) {
  const label = scenes.find(item => item[0] === name)?.[1];
  const group = page.locator('.primary-scenario-controls .dataset-option-grid--scenario');
  await group.getByRole('button', { name:new RegExp(`^${label}`) }).click();
  await page.locator('.primary-scenario-controls .dataset-option-grid--severity').getByRole('button', { name:/^特别严重/ }).click();
  await page.waitForFunction(() => !document.querySelector('.algorithm-start-button')?.disabled);

}
async function execute(label) {
  const response = page.waitForResponse(r => r.url().endsWith('/api/simulate/stream') && r.request().method() === 'POST');
  const run = page.locator('.algorithm-start-button');
  await run.click();
  assert.equal((await response).status(), 200);
  await page.waitForFunction(() => document.querySelector('.replay-button') || document.querySelector('.streaming-terminal')?.textContent?.includes('测试失败：') || document.querySelector('.status-toast--error'));
  if (!await page.locator('.replay-button').count()) throw new Error(`Simulation failed: ${await page.locator('.status-toast').innerText()}`);
  await page.waitForFunction(() => !document.querySelector('.algorithm-start-button')?.disabled);
  const result = await saveDownload('导出完整测试结果', `${label}_result.json`);
  assert.ok(result.replay_session_id, 'A real backend replay must be created');
  assert.ok(result.reports[0].execution_evidence);
  console.log(`Verified ${label}: ${result.replay_session_id}`);
  records.push({ label, replay_id: result.replay_session_id, evidence: result.reports[0].execution_evidence });
  return result;
}
try {
  let healthy = false;
  for (let attempt = 0; attempt < 20; attempt++) {
    try { healthy = (await page.request.get(`${base}/api/health`)).ok(); } catch { /* server starting */ }
    if (healthy) break;
    await new Promise(resolve => setTimeout(resolve,500));
  }
  assert.ok(healthy, 'Start FastAPI before running browser tests');
  let result;
  if (resumeFrom) {
    const files = (await fs.readdir(output)).filter(name => name.endsWith('_result.json') && name !== 'replay_result.json');
    assert.equal(files.length,17,'Resume requires all 17 successful execution records');
    for (const filename of files) {
      const previous = JSON.parse(await fs.readFile(path.join(output,filename),'utf8'));
      assert.ok(previous.replay_session_id);
      records.push({label:filename.replace('_result.json',''),replay_id:previous.replay_session_id,evidence:previous.reports[0].execution_evidence});
    }
    result = JSON.parse(await fs.readFile(path.join(output,'reinforcement_learning_result.json'),'utf8'));
    await goto(`replay?replay_id=${result.replay_session_id}`);
  } else {
  await goto('train');
  await page.locator('.dataset-option-grid--scenario button').first().waitFor();
  for (const [,label] of scenes) {
    await page.locator('.dataset-option-grid--scenario').getByRole('button',{name:new RegExp(`^${label}`)}).click();
    await page.locator('.scene-description-field textarea').fill(`场景备注 ${label}`);
    assert.equal(await page.locator('.dataset-option-grid--severity button').count(),4);
  }
  await button('算法参数').click();
    // The label-based lookup survives changes in the layout of parameter cards.
  const lr = page.locator('label.field').filter({ has: page.locator('.field__label', { hasText: '学习率' }) }).locator('input');
  await lr.fill('0.0004');
  await button('仿真场景参数').click();
  const interval = page.locator('label.field').filter({ hasText: '评估间隔' }).locator('input');
  assert.equal(await interval.inputValue(), '4');
  await button('算法参数').click();
  assert.equal(await lr.inputValue(), '0.0004');
  await page.getByRole('link', { name: '策略仿真', exact: true }).click();
  await page.getByRole('link', { name: '模型训练', exact: true }).click();
  assert.equal(await lr.inputValue(), '0.0004', 'Training form must survive navigation');
  await lr.fill('0.0003');
  assert.equal(await button('测试大纲 · 24 用例').count(),0);
  await goto('device');
  await page.locator('.dataset-option-grid--scenario button').first().waitFor();
  for (const [,label] of scenes) {
    await page.locator('.dataset-option-grid--scenario').getByRole('button',{name:new RegExp(`^${label}`)}).click();
    assert.equal(await page.locator('.dataset-option-grid--severity button').count(),4);
  }
  const capabilities = await page.locator('.capability-overview').innerText();
  for (const mode of ['用户直连','中继转发','单播','组播','广播播发']) assert.ok(capabilities.includes(mode));

  await goto('tester');
  await page.locator('.primary-scenario-controls .dataset-option-grid--scenario button').first().waitFor();
  await button('策略调度').click();
  for (const [name] of scenes) {
    await selectScene(name);
    const users = Number(await page.locator(".metric-card--users strong").innerText());
    assert.equal(Number(await page.locator('.metric-card--users strong').innerText()),users);
    const result = await execute(name);
    assert.equal(result.reports[0].final_state.total_users,users);
    const initial = await saveDownload('导出灾害初始场景',`${name}_initial.json`);
    const deployed = await saveDownload('导出部署后场景',`${name}_deployed.json`);
    assert.equal(initial.nodes.filter(node => node.type === 'USER').length,users);
    assert.equal(deployed.nodes.filter(node => node.type === 'USER').length,users);
    assert.deepEqual(deployed.execution_evidence,result.reports[0].execution_evidence);
  }
  await selectScene('typhoon_residual');
  for (const mode of ['5G_700MHz','WiFi6','Satellite_Ka','Shortwave_HF']) {
    await page.locator('.execution-config select').nth(2).selectOption(mode);
    const result = await execute(`communication_${mode}`);
    const allocations = result.reports[0].execution_evidence.allocations;
    assert.ok(allocations.length);
    assert.ok(allocations.every(row => row.mode === mode));
  }
  await page.locator('.execution-config select').nth(2).selectOption('');
  for (const transport of ['direct','relay']) {
    for (const delivery of ['unicast','multicast','broadcast']) {
      await page.locator('.execution-config select').nth(0).selectOption(transport);
      await page.locator('.execution-config select').nth(1).selectOption(delivery);
      const result = await execute(`${transport}_${delivery}`);
      const evidence = result.reports[0].execution_evidence;
      assert.equal(evidence.transport_mode,transport);
      assert.equal(evidence.delivery_mode,delivery);
      assert.ok(evidence.mode_records.find(row => row.mode === delivery).selected);
    }
  }
  await button('随机优化控制').click();
  assert.equal((await execute('random_optimization')).reports[0].execution_evidence.logic_type,'random_optimization');
  await page.locator('.execution-config select').nth(0).selectOption('direct');
  await button('强化学习').click();
  result = await execute('reinforcement_learning');
  assert.equal(result.reports[0].execution_evidence.logic_type,'reinforcement_learning');
  await page.locator('.replay-button').click();
  }
  await page.locator('.experiment-select select').waitFor();
  await page.waitForFunction(id => document.querySelector('.experiment-select select')?.value === id,result.replay_session_id);
  const slider = page.locator('input[type="range"]');
  await slider.fill(await slider.getAttribute('max'));
  await slider.dispatchEvent('change');
  await button('执行核验').click();
  await page.locator('.replay-evidence-dialog .execution-evidence').waitFor();
  const replayReport = await saveDownload('导出完整测试结果','replay_result.json');
  assert.deepEqual(replayReport.reports[0].execution_evidence,result.reports[0].execution_evidence);
  await page.screenshot({ path:path.join(output,'replay.png') });
  await button('关闭').click();

  await goto('tester');
  await page.locator('.primary-scenario-controls .dataset-option-grid--scenario button').first().waitFor();
  await button('策略调度').click();
  await page.route('**/api/simulate/stream', route => route.fulfill({status:500,contentType:'application/json',body:JSON.stringify({detail:'浏览器错误处理回归：服务不可用'})}));
  await page.locator('.algorithm-start-button').click();
  await page.getByText(/测试失败：浏览器错误处理回归/).first().waitFor();
  assert.equal(await page.locator('.replay-button').count(),0);
  assert.equal(await page.locator('.execution-evidence').count(),0);
  assert.equal(await button('导出部署后场景').isDisabled(),true);
  assert.deepEqual(errors,[]);
  await fs.writeFile(path.join(output,'verification.json'),JSON.stringify({status:'passed',browser_errors:errors,records},null,2));
  console.log(`Passed: five scenes, four communication modes, six transport/delivery combinations, three logic paths, exports, replay, and failure handling. Artifacts: ${output}`);
} catch (error) {
  await page.screenshot({ path:path.join(output,'failure.png') }).catch(()=>{});
  await fs.writeFile(path.join(output,'failure.txt'),`${error.stack}\nBrowser errors: ${JSON.stringify(errors)}`);
  throw error;
} finally { await browser.close(); }
