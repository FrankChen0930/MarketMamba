// Only the already-public repo mapping is bundled. Never read formal Data here.
import { readFile, writeFile } from 'node:fs/promises';
const source = JSON.parse(await readFile(new URL('../../backend/ticker_mapping.json', import.meta.url), 'utf8'));
const names = {};
for (const [ticker, value] of Object.entries(source).sort(([a], [b]) => a.localeCompare(b, 'en'))) {
  const code = ticker.replace(/\.(TW|TWO)$/, '');
  if (typeof value === 'string' && value.trim()) names[code] ??= value.trim();
}
await writeFile(new URL('../src/api/referenceNames.json', import.meta.url), JSON.stringify(names) + '\n');
console.log(`Bundled ${Object.keys(names).length} public company names`);
