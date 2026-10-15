// Render the offline briefing and exercise its actual user interactions.
// Usage: PLAYWRIGHT_BROWSERS_PATH=/tmp/ssqa-browsers node render_and_check.cjs
const { chromium } = require(process.env.SSQA_PLAYWRIGHT_MODULE || 'playwright');
const fs = require('fs');
const path = require('path');
const { pathToFileURL } = require('url');

(async () => {
  const dir = __dirname;
  const browser = await chromium.launch({headless: true, args: ['--no-sandbox']});
  const page = await browser.newPage({viewport: {width: 1440, height: 1100}, deviceScaleFactor: 1.5});
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.goto(pathToFileURL(path.join(dir, 'index.html')).href);
  await page.evaluate(() => document.fonts.ready);
  await page.waitForSelector('#chart svg');
  if (await page.locator('[role=tab]').count() !== 11) throw Error('Missing component tabs');
  for (let i = 0; i < 11; ++i) {
    await page.locator('#module-tab-' + i).click();
    if (await page.locator('#module-detail h3').innerText() === '') throw Error('Missing module explanation');
  }
  await page.locator('#module-tab-0').click();
  for (const condition of ['20/0', '10/0', '20/0.3', '10/0.3']) {
    await page.locator('#condition').selectOption(condition);
    for (const metric of ['rsum', 'i2t_R@1', 't2i_R@1']) {
      await page.locator('#metric').selectOption(metric);
      if (await page.locator('#chart circle').count() !== 20) throw Error('Wrong chart point count');
    }
  }
  await page.locator('#condition').selectOption('20/0');
  await page.locator('#metric').selectOption('rsum');
  await page.locator('#legend input').first().uncheck();
  if (await page.locator('#chart circle').count() !== 15) throw Error('Legend toggle does not work');
  await page.locator('#legend input').first().check();
  await page.locator('#stages').fill('1');
  if (await page.locator('#stage-value').innerText() !== '253.34') throw Error('Stage data mismatch');
  await page.locator('#stages').fill('8');
  if (await page.locator('#stage-value').innerText() !== '412.22') throw Error('Stage data mismatch');
  if (await page.locator('#comparison-table tr').count() !== 4) throw Error('Missing conditions in table');
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({path:path.join(dir, 'preview.png'), fullPage:true});
  await page.locator('.architecture').screenshot({path:path.join(dir, 'architecture.png'), scale:'css'});
  console.log('Desktop interactions and architecture export passed.');
  const printPage = await browser.newPage();
  await printPage.goto(pathToFileURL(path.join(dir, 'briefing_print.html')).href);
  await printPage.pdf({path:path.join(dir,'briefing.pdf'), format:'A4', printBackground:true, preferCSSPageSize:true, displayHeaderFooter:true,
    headerTemplate:'<span></span>', footerTemplate:'<div style="font-size:8px;color:#64716a;width:100%;text-align:center">SSQA · 2026-10-15 · <span class="pageNumber"></span> / <span class="totalPages"></span></div>'});
  console.log('PDF exported.');
  await printPage.close();
  await page.setViewportSize({width:390,height:844});
  await page.emulateMedia({media:'screen'});
  await page.screenshot({path:path.join(dir,'mobile.png'),fullPage:true});
  const overflow=await page.evaluate(()=>document.documentElement.scrollWidth>window.innerWidth);
  if(overflow) throw Error('Mobile page overflows viewport');
  const brokenLinks=await page.evaluate(()=>Array.from(document.querySelectorAll('a[href]')).map(a=>a.getAttribute('href')).filter(h=>!h.startsWith('#')));
  for(const link of brokenLinks){if(!fs.existsSync(path.resolve(dir,link)))throw Error('Missing linked file '+link)}
  if(errors.length)throw Error(errors.join('\n'));
  const result={date:'2026-10-15',repository_tests:JSON.parse(fs.readFileSync(path.join(dir,'verification.json'),'utf8')).repository_tests,browser_checks:{component_tabs:11,condition_metric_combinations:12,legend_toggle:true,stage_slider:true,table_rows:4,mobile_width:390,mobile_overflow:false,page_errors:errors,local_links:'all exist'},large_experiments_rerun:false};
  fs.writeFileSync(path.join(dir,'verification.json'),JSON.stringify(result,null,2));
  await browser.close();
  console.log(JSON.stringify(result));
})().catch(e=>{console.error(e);process.exit(1)});
