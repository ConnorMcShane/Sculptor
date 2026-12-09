// Capture one view of a generated model from the running Sculptor app.
// Usage: node scripts/screenshot.cjs --job <id> --view front|side|rear --out <png>
//        [--port 8000] [--theme light|dark]
// Uses the system Google Chrome. Output is for local checks; do not commit model renders of people.
const puppeteer = require('puppeteer-core')
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

function parseArgs(argv) {
  const args = {}
  for (let i = 0; i < argv.length; i += 2) args[argv[i].replace(/^--/, '')] = argv[i + 1]
  return args
}

async function main() {
  const args = parseArgs(process.argv.slice(2))
  const { job, out } = args
  const view = args.view || 'front'
  const port = args.port || '8000'
  const theme = args.theme || 'light'
  if (!job || !out) throw new Error('usage: --job <id> --view front|side|rear --out <png>')
  if (!['front', 'side', 'rear'].includes(view)) throw new Error(`unknown view: ${view}`)

  const browser = await puppeteer.launch({
    executablePath: CHROME,
    headless: true,
    defaultViewport: { width: 1440, height: 900, deviceScaleFactor: 1 },
    args: ['--use-gl=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'],
  })
  try {
    const page = await browser.newPage()
    page.on('pageerror', () => {})
    await page.evaluateOnNewDocument(
      (id, t) => {
        localStorage.setItem('pixal3d-selected', id)
        localStorage.setItem('sculptor-theme', t)
      },
      job,
      theme,
    )
    await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: 'load' })
    await sleep(10000)
    await page.$$eval(
      'button',
      (buttons, name) => {
        const button = buttons.find((b) => b.textContent.trim().toLowerCase() === name)
        if (button) button.click()
      },
      view,
    )
    await sleep(3000)
    await page.screenshot({ path: out })
    console.log(`saved ${out}`)
  } finally {
    await browser.close()
  }
}

main().catch((error) => {
  console.error(error.message)
  process.exit(1)
})
