// Copyright (c) 2026 Mark Vriesenga
// SPDX-License-Identifier: MIT
// Licensed under the MIT License. See the LICENSE file in the project root.

import * as http from 'http';
import * as fs from 'fs';
import * as path from 'path';
import { randomUUID, createHash } from 'crypto';
import { processPdf } from './processPdf';
import { getConfig } from './config';
import { AUDIENCES, MODES, parseMode, Mode, DEFAULT_VOICES, Presentation } from './modes';
import { VOICE_IDS, ElevenLabsTTS, ttsModel, voiceSettingsFor } from './ttsConverter';
import { DEFAULT_TUNING, TUNING_RANGES, readTunings, tuningOf, validateTuning, writeTuning } from './voiceSettings';
import { audioTagsEnabled } from './ttsConverter';
import { PREVIEW_CASES } from './previewCases';
import { complete, assertLlmReady, LLM_PROVIDERS, llmModel, llmProvider, providerInfo, baseUrlFor, keyFor, listModels } from './llm';
import { VOICE_SERVERS, voiceServerId } from './voiceServer';
import { heygenKey, listHeyGenVoices, synthesizeHeyGen } from './heygen';
import { readSettings, writeSettings, setEnvValue, MAX_TEXT_CHARS } from './settings';
import { currentRules, validateRules, saveRules } from './pronunciation';

const PORT = Number(process.env.PORT || 3000);
const MAX_UPLOAD_BYTES = 50 * 1024 * 1024;

const voiceServer = (process.env.VOICE_PROVIDER || 'elevenlabs').toLowerCase();
if (voiceServer === 'elevenlabs' && !process.env.ELEVENLABS_API_KEY) {
  console.error('ERROR: ELEVENLABS_API_KEY must be set (see .env)');
  process.exit(1);
}
if (voiceServer === 'heygen' && !process.env.HEYGEN_API_KEY) {
  console.error('ERROR: HEYGEN_API_KEY must be set (see .env)');
  process.exit(1);
}
try {
  assertLlmReady();
} catch (error) {
  console.error(`ERROR: ${error instanceof Error ? error.message : String(error)}`);
  process.exit(1);
}

const config = getConfig();

interface Job {
  id: string;
  file: string;
  mode: Mode;
  status: 'running' | 'done' | 'failed' | 'cancelled';
  step: number;
  sectionsDone: number;
  sectionsTotal: number;
  log: string[];
  startedAt: number;
  finishedAt?: number;
  result?: { url: string; file: string; sections: number; durationSeconds: number; sizeBytes: number };
  error?: string;
}

const jobs = new Map<string, Job>();
let activeJob: Job | null = null;
let activeAbort: AbortController | null = null;

const MODE_INFO: Record<string, string> = {
  narration: 'One voice reads the cleaned text, section by section.',
  podcast: 'Two hosts discuss the material in a conversational show.',
  debate: 'Two speakers argue for and against the ideas in the text.',
  summary: 'A short spoken overview of the key points.',
  'deep-dive': 'A long, thorough two-voice walk through every section.',
};

function describeMode(m: string): string {
  const audience = AUDIENCES.find(a => m.startsWith(`${a}-`));
  const format = audience ? m.slice(audience.length + 1) : m;
  const base = MODE_INFO[format] || '';
  return audience ? `${base} Pitched at a ${audience} listener.` : base;
}

function modeOptions(): string {
  const general = MODES.filter(m => !AUDIENCES.some(a => m.startsWith(`${a}-`)));
  const groups: [string, readonly string[]][] = [
    ['General', general],
    ...AUDIENCES.map(a => [a[0].toUpperCase() + a.slice(1), MODES.filter(m => m.startsWith(`${a}-`))] as [string, string[]]),
  ];
  return groups.map(([label, ms]) =>
    `<optgroup label="${label}">${ms.map(m => `<option value="${m}" data-desc="${describeMode(m)}">${m}</option>`).join('')}</optgroup>`
  ).join('');
}

const PAGE = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PDF to Audiobook</title>
<style>
:root { --bg:#f6f8fa; --card:#fff; --fg:#1a1a1a; --muted:#656d76; --accent:#1f6feb; --line:#d0d7de; --ok:#1a7f37; --err:#cf222e; --errbg:#ffebe9; --okbg:#dafbe1; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg:#0d1117; --card:#161b22; --fg:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --line:#30363d; --ok:#3fb950; --err:#f85149; --errbg:#3a1d1f; --okbg:#12261a; } }
:root[data-theme="dark"] { --bg:#0d1117; --card:#161b22; --fg:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --line:#30363d; --ok:#3fb950; --err:#f85149; --errbg:#3a1d1f; --okbg:#12261a; }
* { box-sizing:border-box; }
body { margin:0; padding:16px; background:var(--bg); color:var(--fg); font-family:system-ui,sans-serif; line-height:1.45; }
main { max-width:720px; margin:0 auto; }
header { display:flex; justify-content:space-between; align-items:center; gap:12px; }
h1 { font-size:1.4rem; margin:8px 0; }
h2 { font-size:1.05rem; margin:0 0 12px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px; margin-top:16px; }
.drop { border:2px dashed var(--line); border-radius:8px; padding:24px; text-align:center; cursor:pointer; color:var(--muted); }
.drop.over { border-color:var(--accent); color:var(--fg); }
.drop strong { color:var(--fg); word-break:break-all; }
label { display:block; font-weight:600; margin:14px 0 6px; }
select { width:100%; padding:8px; border-radius:6px; border:1px solid var(--line); background:var(--card); color:var(--fg); font-size:1rem; }
.hint { color:var(--muted); font-size:.9rem; margin-top:6px; }
.pron-row { display:flex; align-items:center; gap:8px; padding:6px 0; border-bottom:1px solid var(--line); }
.pron-row label { flex:1; margin:0; }
.pron-edit { flex:1; min-width:0; }
.tabs { display:flex; gap:8px; margin-top:12px; }
.tab { padding:8px 14px; border-radius:8px; border:1px solid var(--line); background:var(--card); color:var(--muted); font:inherit; cursor:pointer; }
.tab.active { color:var(--fg); border-color:var(--accent); font-weight:600; }
.slider { margin-top:14px; }
.slider label { margin:0 0 4px; }
.slider input[type=range] { width:100%; accent-color:var(--accent); }
.slider .hint { margin-top:2px; }
.tv { color:var(--accent); font-weight:600; margin-left:6px; }
.check { display:flex; align-items:center; gap:8px; margin-top:14px; font-weight:400; }
.check input { width:auto; }
select, textarea, input[type=number] { width:100%; padding:8px; border-radius:6px; border:1px solid var(--line); background:var(--card); color:var(--fg); font:inherit; }
textarea { resize:vertical; }
.row2 { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
@media (max-width: 520px) { .row2 { grid-template-columns:1fr; } }
.actions { margin-top:16px; display:flex; gap:8px; }
button { font:inherit; cursor:pointer; }
.primary { background:var(--accent); color:#fff; border:0; border-radius:6px; padding:10px 18px; font-size:1rem; }
.primary:disabled { opacity:.5; cursor:default; }
.ghost { background:none; border:1px solid var(--line); color:var(--fg); border-radius:6px; padding:6px 10px; }
.steps { list-style:none; padding:0; margin:0; display:grid; gap:6px; }
.steps li { display:flex; gap:8px; align-items:center; color:var(--muted); }
.steps li::before { content:'○'; width:1.2em; text-align:center; }
.steps li.active { color:var(--fg); font-weight:600; }
.steps li.active::before { content:'◐'; color:var(--accent); }
.steps li.done::before { content:'●'; color:var(--ok); }
progress { width:100%; height:8px; margin-top:12px; }
.meta { display:flex; justify-content:space-between; color:var(--muted); font-size:.9rem; margin-top:6px; }
details { margin-top:12px; }
pre { background:var(--bg); border:1px solid var(--line); border-radius:6px; padding:10px; max-height:220px; overflow:auto; font-size:.8rem; white-space:pre-wrap; margin:8px 0 0; }
.msg { position:relative; border-radius:8px; padding:12px 44px 12px 14px; margin-top:16px; border:1px solid var(--line); }
.msg.error { background:var(--errbg); border-color:var(--err); }
.msg.success { background:var(--okbg); border-color:var(--ok); }
.msg.info { background:var(--card); }
.msg .close { position:absolute; top:8px; right:8px; background:none; border:0; color:var(--fg); font-size:1.2rem; line-height:1; padding:4px 8px; border-radius:4px; }
.msg .close:hover, .msg .close:focus-visible { background:var(--line); }
audio { width:100%; margin-top:10px; }
.lib { list-style:none; padding:0; margin:0; }
.lib li { border-top:1px solid var(--line); padding:10px 0; }
.lib li:first-child { border-top:0; }
.lib .row { display:flex; justify-content:space-between; gap:8px; align-items:center; flex-wrap:wrap; }
.lib .name { font-weight:600; word-break:break-all; }
.lib .info { color:var(--muted); font-size:.85rem; }
.lib a { color:var(--accent); }
.lib .right { display:flex; align-items:center; gap:10px; }
.lib .icon { background:none; border:1px solid transparent; border-radius:6px; padding:4px 6px; line-height:1; color:var(--muted); display:inline-flex; }
.lib .icon:hover { border-color:var(--line); color:inherit; }
.lib .icon.danger:hover { color:#c0392b; }
.empty { color:var(--muted); }
[hidden] { display:none !important; }
</style>
</head>
<body>
<main>
<header>
<h1>PDF to Audiobook</h1>
<button class="ghost" id="theme" aria-label="Toggle theme">Theme</button>
</header>

<nav class="tabs" aria-label="Sections">
<button class="tab active" id="tabConvert" type="button">Convert</button>
<button class="tab" id="tabTune" type="button">Voice tuning</button>
<button class="tab" id="tabPron" type="button">Pronunciation</button>
<button class="tab" id="tabSettings" type="button">Settings</button>
</nav>

<div id="messages" aria-live="polite"></div>

<div id="convertTab">

<section class="card" id="form">
<h2>New conversion</h2>
<div class="drop" id="drop" tabindex="0" role="button" aria-label="Choose a PDF">
<div id="dropText">Drop a PDF here or click to choose (max 50 MB)</div>
</div>
<input type="file" id="pdf" accept="application/pdf" hidden>
<label for="mode">Mode</label>
<select id="mode">${modeOptions()}</select>
<div class="hint" id="modeDesc"></div>
<div class="row2">
<div><label for="speaker1">Speaker 1</label><select id="speaker1">${voiceOptions(DEFAULT_VOICES.speaker1)}</select></div>
<div><label for="speaker2">Speaker 2</label><select id="speaker2">${voiceOptions(DEFAULT_VOICES.speaker2)}</select></div>
</div>
<label for="intro">Introduction (read at the start of the audiobook)</label>
<textarea id="intro" rows="4" placeholder="Leave empty for no introduction"></textarea>
<label for="outro">Outroduction (read at the end of the audiobook)</label>
<textarea id="outro" rows="4" placeholder="Leave empty for no outroduction"></textarea>
<div class="actions"><button class="ghost" id="saveText">Save introduction and outroduction for this mode</button></div>
<div class="actions"><button class="primary" id="go" disabled>Convert</button><button id="stop" type="button" hidden>Stop</button></div>
</section>

<section class="card" id="progressCard" hidden>
<h2 id="jobTitle">Converting</h2>
<ol class="steps" id="steps">
<li>Extract text from PDF</li>
<li>Clean sections with Claude</li>
<li>Build script</li>
<li>Generate audio</li>
</ol>
<progress id="bar" max="100" value="0"></progress>
<div class="meta"><span id="stepInfo"></span><span id="elapsed">0:00</span></div>
<details><summary>Log</summary><pre id="log"></pre></details>
</section>

<section class="card">
<div class="row" style="display:flex;justify-content:space-between;align-items:center">
<h2 style="margin:0">Library</h2>
<button class="ghost" id="refresh">Refresh</button>
</div>
<ul class="lib" id="lib" style="margin-top:12px"></ul>
</section>
</div>

<section class="card" id="tuneTab" hidden>
<h2>Voice tuning</h2>
<label for="tuneVoice">Voice</label>
<select id="tuneVoice">${voiceOptions('matilda')}</select>
<p class="hint" id="tuneNote"></p>

<div class="slider"><label for="t-stability">Stability <span class="tv" id="tv-stability"></span></label>
<input type="range" id="t-stability" min="0" max="1" step="0.01">
<p class="hint">Low gives more expression and variation between takes. High gives a steadier, flatter read.</p></div>

<div class="slider"><label for="t-similarity">Similarity <span class="tv" id="tv-similarity"></span></label>
<input type="range" id="t-similarity" min="0" max="1" step="0.01">
<p class="hint">How closely the output follows the voice itself. High sounds more like the source; very high can add noise on weak recordings.</p></div>

<div class="slider" id="styleRow"><label for="t-style">Style <span class="tv" id="tv-style"></span></label>
<input type="range" id="t-style" min="0" max="1" step="0.01">
<p class="hint">Exaggeration of the speaking style. Adds delay and can make the voice less stable.</p></div>

<div class="slider" id="speedRow"><label for="t-speed">Speed <span class="tv" id="tv-speed"></span></label>
<input type="range" id="t-speed" min="0.7" max="1.2" step="0.01">
<p class="hint">Speaking rate. 1.00 is the voice's natural pace. Values far from 1.00 can lower quality.</p></div>

<div class="slider"><label for="t-trim">Level trim <span class="tv" id="tv-trim"></span> dB</label>
<input type="range" id="t-trim" min="-6" max="6" step="0.5">
<p class="hint">Adds or removes loudness for this voice after the two voices are levelled. Capped so it never clips.</p></div>

<div class="slider"><label for="t-pause">Pause length <span class="tv" id="tv-pause"></span>×</label>
<input type="range" id="t-pause" min="0.5" max="2" step="0.05">
<p class="hint">Scales the pauses that follow this voice's speech. Above 1 gives more room; below 1 speeds the conversation up.</p></div>

<div class="slider" id="cloneRow"><label for="t-clone">Clone strength <span class="tv" id="tv-clone"></span></label>
<input type="range" id="t-clone" min="0" max="1" step="0.01">
<p class="hint">How closely a professional clone is applied. ElevenLabs recommends 0 for most uses and 0.5 if the clone sounds wrong. Only for eleven_v4.</p></div>

<label for="t-norm">Text normalization</label>
<select id="t-norm"><option value="auto">Auto: the system decides</option><option value="on">On: always spell out numbers and abbreviations</option><option value="off">Off: read the text as written</option></select>

<label for="t-seed">Seed</label>
<input type="number" id="t-seed" min="0" max="4294967295" placeholder="Empty = random">
<p class="hint">The same seed and settings give the same result, as far as the service can manage. Empty means a new random result each time.</p>

<label class="check"><input type="checkbox" id="tuneBoost"> Speaker boost (sharper match to the voice)</label>

<label class="check"><input type="checkbox" id="audioTags"> Delivery tags in scripts ([laughs], [sighs], [whispers]). eleven_v4 only; applies to all voices.</label>

<label for="previewCase">Test case</label>
<select id="previewCase">${PREVIEW_CASES.map((c, i) => `<option value="${i}">${i + 1}. ${c.name}</option>`).join('')}</select>
<label for="previewText">Preview text</label>
<textarea id="previewText" rows="6" maxlength="1000"></textarea>

<div class="actions">
<button class="ghost" id="tunePreview" type="button">Preview</button>
<button class="primary" id="tuneSave" type="button">Save for this voice</button>
<button class="ghost" id="tuneReset" type="button">Reset to default</button>
</div>
<audio id="tuneAudio" controls hidden style="width:100%;margin-top:12px"></audio>
</section>

<section class="card" id="pronTab" hidden>
<h2>Pronunciation</h2>
<p class="hint">Play each spelling and tick it only when it sounds right. Only ticked spellings are used in audio generation. New spellings start unticked.</p>
<p class="hint" id="pronCount"></p>
<div id="pronList"></div>
<div class="row2" style="margin-top:14px">
<div><label for="pronWord">Word as written</label><input type="text" id="pronWord" placeholder="SysML"></div>
<div><label for="pronSay">How it is said</label><input type="text" id="pronSay" placeholder="sis em el"></div>
</div>
<div class="actions"><button class="ghost" id="pronAdd" type="button">Add spelling</button><button class="primary" id="pronSave" type="button">Save pronunciations</button></div>
<audio id="pronAudio" controls hidden style="width:100%;margin-top:12px"></audio>
<div class="msg info" id="pronSuggest" hidden style="margin-top:12px"></div>

<details style="margin-top:18px">
<summary><strong>Guide: writing phonetic spellings</strong></summary>
<ol class="hint" style="font-size:.95rem;line-height:1.5">
<li>Write the word the way it sounds in your voice, using ordinary letters. Do not use IPA symbols here.</li>
<li>Split the word into syllables with spaces: <code>SysML</code> becomes <code>sis em el</code>.</li>
<li>Spell acronyms letter by letter, with a space between: <code>PDF</code> becomes <code>P D F</code>.</li>
<li>Use common spellings for long vowels: <code>ee</code> (seen), <code>ay</code> (say), <code>oh</code> (go), <code>eye</code> (buy).</li>
<li>Write numbers and symbols as words: <code>3.7x</code> becomes <code>three point seven times</code>.</li>
<li>Use lowercase unless a capital changes the sound.</li>
<li>Keep each spelling short. Play it, change one thing, and play again until it is right.</li>
<li>Tick the box only after you have heard the spelling in your voice.</li>
</ol>
<p class="hint" style="font-size:.95rem">Examples: <code>Nguyen = win</code>, <code>Søren = SUR en</code>, <code>Zürich = TSUR ik</code>, <code>kubectl = cube control</code>, <code>nginx = engine ex</code>.</p>
</details>
</section>

<section class="card" id="settingsTab" hidden>
<h2>Language model</h2>
<p class="hint">Used to clean the text and write the scripts. Keys are read from and saved to <code>.env</code>.</p>
<label for="llmProvider">Provider</label>
<select id="llmProvider">${LLM_PROVIDERS.map(p => `<option value="${p.id}">${p.label}</option>`).join('')}</select>

<div id="llmBaseRow" hidden>
<label for="llmBase">Server address</label>
<input type="text" id="llmBase" placeholder="http://localhost:1234/v1">
</div>

<div id="llmKeyRow" hidden>
<label for="llmKey">API key</label>
<p class="hint" id="llmKeyStatus"></p>
<input type="password" id="llmKey" autocomplete="off" placeholder="Paste the key">
<div class="actions" id="llmKeyActions" hidden><button class="ghost" id="llmKeyChange" type="button">Replace the saved key</button></div>
</div>

<label for="llmModel">Model</label>
<select id="llmModel"><option value="">Load the models first</option></select>
<div class="actions">
<button class="ghost" id="llmLoad" type="button">Load models</button>
<button class="primary" id="llmSave" type="button">Save language model</button>
</div>

<h2 style="margin-top:24px">Voice server</h2>
<p class="hint">Produces the speech. ElevenLabs keeps every tuning and pronunciation feature. HeyGen speaks each line on its own, without dialogue takes or per-voice tuning.</p>
<label for="voiceProvider">Voice server</label>
<select id="voiceProvider">${VOICE_SERVERS.map(v => `<option value="${v.id}"${v.unavailable ? ' disabled' : ''}>${v.label}${v.unavailable ? ' (no speech output)' : ''}</option>`).join('')}</select>
<p class="hint" id="voiceUnavailable"></p>
<div id="voiceKeyRow" hidden>
<label for="voiceKey">HeyGen API key</label>
<p class="hint" id="voiceKeyStatus"></p>
<input type="password" id="voiceKey" autocomplete="off" placeholder="Paste the key">
</div>
<div class="actions"><button class="primary" id="voiceSave" type="button">Save voice server</button></div>
</section>
</main>
<script>
const $ = id => document.getElementById(id);
const pdf = $('pdf'), go = $('go'), drop = $('drop'), mode = $('mode');
let file = null, timer = null;

try { const t = localStorage.getItem('theme'); if (t) document.documentElement.dataset.theme = t; } catch {}
$('theme').onclick = () => {
  const cur = document.documentElement.dataset.theme || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
  const next = cur === 'dark' ? 'light' : 'dark';
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem('theme', next); } catch {}
};

function showMessage(kind, text) {
  // The owner asked for status and confirmation messages to stay hidden; only errors are shown.
  if (kind !== 'error') return;
  const box = document.createElement('div');
  box.className = 'msg ' + kind;
  box.setAttribute('role', kind === 'error' ? 'alert' : 'status');
  const span = document.createElement('span');
  span.textContent = text;
  const close = document.createElement('button');
  close.className = 'close';
  close.setAttribute('aria-label', 'Close');
  close.textContent = '×';
  close.onclick = () => box.remove();
  box.append(span, close);
  $('messages').prepend(box);
}

function fmtTime(s) { s = Math.max(0, Math.round(s)); const m = Math.floor(s / 60); return m + ':' + String(s % 60).padStart(2, '0'); }
function fmtSize(b) { return b > 1048576 ? (b / 1048576).toFixed(1) + ' MB' : Math.round(b / 1024) + ' KB'; }

function loadSettings() {
  fetch('/settings?mode=' + encodeURIComponent(mode.value))
    .then(r => r.json())
    .then(d => { $('intro').value = d.intro; $('outro').value = d.outro; })
    .catch(() => showMessage('error', 'Could not load the introduction and outroduction.'));
}
async function saveSettings() {
  try {
    const res = await fetch('/settings', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ mode: mode.value, intro: $('intro').value, outro: $('outro').value }) });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || res.statusText);
    showMessage('info', 'Saved the introduction and outroduction for ' + mode.value + '.');
  } catch (err) {
    showMessage('error', 'Save failed: ' + err.message);
  }
}
function updateDesc() { $('modeDesc').textContent = mode.selectedOptions[0]?.dataset.desc || ''; }
mode.onchange = () => { updateDesc(); loadSettings(); try { localStorage.setItem('mode', mode.value); } catch {} };
try { const m = localStorage.getItem('mode'); if (m && [...mode.options].some(o => o.value === m)) mode.value = m; } catch {}
updateDesc();
loadSettings();

function setFile(f) {
  if (!f) return;
  if (!/\\.pdf$/i.test(f.name)) { showMessage('error', f.name + ' is not a PDF.'); return; }
  if (f.size > 50 * 1024 * 1024) { showMessage('error', f.name + ' is larger than 50 MB.'); return; }
  file = f;
  $('dropText').innerHTML = '';
  const s = document.createElement('strong'); s.textContent = f.name;
  $('dropText').append(s, document.createTextNode(' (' + fmtSize(f.size) + ') — click to change'));
  go.disabled = false;
}
drop.onclick = () => pdf.click();
drop.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pdf.click(); } };
pdf.onchange = () => setFile(pdf.files[0]);
['dragenter', 'dragover'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', e => setFile(e.dataTransfer.files[0]));

function renderJob(job) {
  $('progressCard').hidden = false;
  $('jobTitle').textContent = (job.status === 'running' ? 'Converting ' : job.status === 'done' ? 'Finished ' : job.status === 'cancelled' ? 'Stopped ' : 'Failed ') + job.file + ' (' + job.mode + ')';
  [...$('steps').children].forEach((li, i) => {
    const n = i + 1;
    li.className = job.status === 'done' || n < job.step ? 'done' : n === job.step && job.status === 'running' ? 'active' : '';
  });
  let pct = job.status === 'done' ? 100 : Math.max(0, job.step - 1) * 25;
  if (job.step === 2 && job.sectionsTotal) pct = 25 + 25 * job.sectionsDone / job.sectionsTotal;
  if (job.step === 3 && job.sectionsTotal) pct = 50 + 25 * job.sectionsDone / job.sectionsTotal;
  $('bar').value = pct;
  const label = job.step === 2 ? 'Section ' : job.step === 3 ? 'Script section ' : '';
  $('stepInfo').textContent = label && job.sectionsTotal ? label + job.sectionsDone + ' of ' + job.sectionsTotal : job.status === 'running' ? 'Step ' + job.step + ' of 4' : '';
  const end = job.finishedAt || Date.now();
  $('elapsed').textContent = fmtTime((end - job.startedAt) / 1000);
  const log = $('log');
  const atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 4;
  log.textContent = job.log.join('\\n');
  if (atBottom) log.scrollTop = log.scrollHeight;
}

async function poll(id) {
  clearTimeout(timer);
  try {
    const res = await fetch('/jobs/' + id);
    const job = await res.json();
    if (!res.ok) throw new Error(job.error || res.statusText);
    renderJob(job);
    if (job.status === 'running') { $('stop').hidden = false; timer = setTimeout(() => poll(id), 1500); return; }
    $('stop').hidden = true;
    $('stop').disabled = false;
    go.disabled = !file;
    if (job.status === 'cancelled') {
      return;
    } else if (job.status === 'done') {
      showMessage('success', 'Done: ' + job.result.file + ' — ' + job.result.sections + ' sections, ' + fmtTime(job.result.durationSeconds) + '.');
      loadLibrary(job.result.file);
    } else {
      showMessage('error', 'Conversion failed: ' + job.error);
    }
  } catch (err) {
    showMessage('error', 'Lost contact with the server: ' + err.message);
    timer = setTimeout(() => poll(id), 5000);
  }
}

go.onclick = async () => {
  if (!file) return;
  go.disabled = true;
  try {
    const res = await fetch('/convert', { method: 'POST', headers: { 'X-Filename': encodeURIComponent(file.name), 'X-Mode': mode.value, 'X-Speaker1': $('speaker1').value, 'X-Speaker2': $('speaker2').value }, body: file });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || res.statusText);
    showMessage('info', 'Started ' + file.name + '. It takes about as long as the audio plays, plus processing. You can leave this page and come back.');
    poll(data.id);
  } catch (err) {
    showMessage('error', err.message);
    go.disabled = false;
  }
};

$('stop').onclick = async () => {
  $('stop').disabled = true;
  try {
    const res = await fetch('/jobs/stop', { method: 'POST' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || res.statusText);
  } catch (err) {
    showMessage('error', 'Could not stop: ' + err.message);
    $('stop').disabled = false;
  }
};

function hiddenLibraryItems() {
  try { return JSON.parse(localStorage.getItem('hiddenLibrary') || '[]'); } catch { return []; }
}
let libraryItems = [];
function hideLibraryItem(file) {
  const it = libraryItems.find(x => x.file === file);
  if (!it) return;
  const list = hiddenLibraryItems(); list.push(it.file + '|' + it.modified);
  try { localStorage.setItem('hiddenLibrary', JSON.stringify(list)); } catch {}
}
async function loadLibrary(highlight) {
  const lib = $('lib');
  try {
    const res = await fetch('/library');
    let items = await res.json();
    if (!res.ok) throw new Error(items.error || res.statusText);
    libraryItems = items;
    lib.innerHTML = '';
    const hidden = hiddenLibraryItems();
    items = items.filter(it => !hidden.includes(it.file + '|' + it.modified));
    if (!items.length) { lib.innerHTML = '<li class="empty">No audiobooks yet.</li>'; return; }
    for (const it of items) {
      const li = document.createElement('li');
      const row = document.createElement('div'); row.className = 'row';
      const left = document.createElement('div');
      const name = document.createElement('div'); name.className = 'name'; name.textContent = it.file;
      const info = document.createElement('div'); info.className = 'info'; info.textContent = fmtSize(it.sizeBytes) + ' · ' + new Date(it.modified).toLocaleString();
      left.append(name, info);
      const right = document.createElement('div'); right.className = 'right';
      const play = document.createElement('button'); play.className = 'ghost'; play.textContent = 'Play';
      const dl = document.createElement('a'); dl.href = it.url + '?download=1'; dl.download = it.file; dl.textContent = 'Download';
      const del = document.createElement('button'); del.className = 'icon danger'; del.title = 'Delete audiobook'; del.setAttribute('aria-label', 'Delete audiobook');
      del.innerHTML = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6M10 11v6M14 11v6"/></svg>';
      const close = document.createElement('button'); close.className = 'icon'; close.title = 'Remove from library'; close.setAttribute('aria-label', 'Remove from library');
      close.innerHTML = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M6 6l12 12M18 6L6 18"/></svg>';
      close.onclick = () => { hideLibraryItem(it.file); li.remove(); if (!lib.children.length) lib.innerHTML = '<li class="empty">No audiobooks yet.</li>'; };
      del.onclick = async () => {
        if (!confirm('Delete ' + it.file + ' from disk? This cannot be undone.')) return;
        try {
          const r = await fetch(it.url, { method: 'DELETE' });
          if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || r.statusText);
          li.remove(); if (!lib.children.length) lib.innerHTML = '<li class="empty">No audiobooks yet.</li>';
        } catch (err) { showMessage('error', 'Could not delete: ' + err.message); }
      };
      right.append(play, dl, del, close);
      row.append(left, right);
      li.append(row);
      const addPlayer = () => {
        if (li.querySelector('audio')) return;
        const a = document.createElement('audio'); a.controls = true; a.src = it.url; li.append(a); return a;
      };
      play.onclick = () => { const a = addPlayer(); if (a) a.play().catch(() => {}); play.hidden = true; };
      if (it.file === highlight) { addPlayer(); play.hidden = true; }
      lib.append(li);
    }
  } catch (err) {
    showMessage('error', 'Could not load library: ' + err.message);
  }
}
$('refresh').onclick = () => loadLibrary();
$('saveText').onclick = saveSettings;

const TUNE_FIELDS = { stability: 't-stability', similarity_boost: 't-similarity', style: 't-style', speed: 't-speed', trim_db: 't-trim', pause_scale: 't-pause', clone_strength: 't-clone' };
const TUNE_READOUTS = { stability: 'tv-stability', similarity_boost: 'tv-similarity', style: 'tv-style', speed: 'tv-speed', trim_db: 'tv-trim', pause_scale: 'tv-pause', clone_strength: 'tv-clone' };
let tuneDefaults = null;
let pronLoaded = false;

function showTab(name) {
  $('convertTab').hidden = name !== 'convert';
  $('tuneTab').hidden = name !== 'tune';
  $('pronTab').hidden = name !== 'pron';
  $('settingsTab').hidden = name !== 'settings';
  $('tabSettings').classList.toggle('active', name === 'settings');
  if (name === 'settings') loadLlm();
  $('tabConvert').classList.toggle('active', name === 'convert');
  $('tabTune').classList.toggle('active', name === 'tune');
  $('tabPron').classList.toggle('active', name === 'pron');
  if (name === 'tune') { loadTuning(); loadGlobal(); }
  if (name === 'pron' && !pronLoaded) loadPronunciations();
}
$('tabConvert').onclick = () => showTab('convert');
$('tabTune').onclick = () => showTab('tune');
$('tabPron').onclick = () => showTab('pron');
let llmState = null;

function llmCurrentProvider() {
  return (llmState && llmState.providers.find(p => p.id === $('llmProvider').value)) || null;
}

function renderLlmProvider() {
  const p = llmCurrentProvider();
  if (!p) return;
  $('llmBaseRow').hidden = !p.hasBase;
  $('llmBase').value = p.baseUrl || '';
  $('llmKeyRow').hidden = !p.keyRequired && p.keyStored === null;
  const stored = p.keyStored === true;
  $('llmKey').hidden = stored;
  $('llmKeyActions').hidden = !stored;
  $('llmKey').value = '';
  $('llmKeyStatus').textContent = p.keyStored === null ? 'This provider needs no key.' : (stored ? 'A key is already saved in .env.' : 'No key saved yet. Paste one below.');
  $('llmModel').innerHTML = '<option value="">Load the models first</option>';
}

function loadLlm() {
  fetch('/llm')
    .then(r => r.json())
    .then(d => {
      llmState = d;
      $('llmProvider').value = d.provider;
      renderLlmProvider();
      $('llmModel').innerHTML = '<option value="' + d.model + '">' + d.model + '</option>';
      $('llmModel').value = d.model;
    })
    .catch(err => showMessage('error', 'Could not load the language model settings: ' + err.message));
}

async function loadLlmModels() {
  const p = llmCurrentProvider();
  const button = $('llmLoad');
  button.disabled = true;
  try {
    const res = await fetch('/llm/models', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ provider: $('llmProvider').value, apiKey: $('llmKey').value, baseUrl: $('llmBase').value }) });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || res.statusText);
    const current = llmState && llmState.provider === $('llmProvider').value ? llmState.model : '';
    const list = data.models.includes(current) || !current ? data.models : [current].concat(data.models);
    $('llmModel').innerHTML = list.map(m => '<option value="' + m + '">' + m + '</option>').join('');
    if (current) $('llmModel').value = current;
    showMessage('info', 'Loaded ' + data.models.length + ' models from ' + (p ? p.label : 'the provider') + '.');
  } catch (err) {
    showMessage('error', 'Could not load the models: ' + err.message);
  } finally {
    button.disabled = false;
  }
}

async function saveLlm() {
  const button = $('llmSave');
  button.disabled = true;
  try {
    const res = await fetch('/llm', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ provider: $('llmProvider').value, model: $('llmModel').value, apiKey: $('llmKey').value, baseUrl: $('llmBase').value }) });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || res.statusText);
    showMessage('info', 'Saved: ' + data.provider + ', ' + data.model + '. The key, if entered, is saved in .env.');
    loadLlm();
  } catch (err) {
    showMessage('error', 'Save failed: ' + err.message);
  } finally {
    button.disabled = false;
  }
}

$('llmProvider').onchange = () => { renderLlmProvider(); };
$('llmKeyChange').onclick = () => { $('llmKey').hidden = false; $('llmKey').focus(); };
$('llmLoad').onclick = loadLlmModels;
$('llmSave').onclick = saveLlm;
$('tabSettings').onclick = () => showTab('settings');
let voiceState = null;

function renderVoiceServer() {
  const v = voiceState && voiceState.providers.find(p => p.id === $('voiceProvider').value);
  if (!v) return;
  $('voiceUnavailable').textContent = v.unavailable || '';
  const needsKey = v.id === 'heygen';
  $('voiceKeyRow').hidden = !needsKey;
  if (needsKey) {
    $('voiceKeyStatus').textContent = v.keyStored ? 'A HeyGen key is already saved in .env. Enter a new one only to replace it.' : 'No HeyGen key saved yet.';
  }
}

function fillSpeakerSelects(voices, defaults) {
  const options = voices.map(v => '<option value="' + v.id + '">' + v.name + '</option>').join('');
  for (const [id, fallback] of [['speaker1', defaults[0]], ['speaker2', defaults[1]]]) {
    const select = $(id);
    const keep = select.value;
    select.innerHTML = options;
    select.value = voices.some(v => v.id === keep) ? keep : (voices.some(v => v.id === fallback) ? fallback : (voices[0] ? voices[0].id : ''));
  }
}

function loadVoice() {
  return fetch('/voice')
    .then(r => r.json())
    .then(d => {
      voiceState = d;
      $('voiceProvider').value = d.provider;
      renderVoiceServer();
      if (d.provider === 'heygen') {
        if (d.error) showMessage('error', 'HeyGen voices: ' + d.error);
        fillSpeakerSelects(d.voices, [d.voices[0] ? d.voices[0].id : '', d.voices[1] ? d.voices[1].id : '']);
      } else {
        fillSpeakerSelects(d.voices, ['matilda', 'mark']);
      }
    })
    .catch(err => showMessage('error', 'Could not load the voice server settings: ' + err.message));
}

async function saveVoice() {
  const button = $('voiceSave');
  button.disabled = true;
  try {
    const res = await fetch('/voice', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ provider: $('voiceProvider').value, apiKey: $('voiceKey').value }) });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || res.statusText);
    $('voiceKey').value = '';
    showMessage('info', 'Saved the voice server: ' + data.provider + '.');
    loadVoice();
  } catch (err) {
    showMessage('error', 'Save failed: ' + err.message);
  } finally {
    button.disabled = false;
  }
}

$('voiceProvider').onchange = renderVoiceServer;
$('voiceSave').onclick = saveVoice;
loadVoice();



function readTuneForm() {
  const tuning = {};
  for (const key of Object.keys(TUNE_FIELDS)) tuning[key] = Number($(TUNE_FIELDS[key]).value);
  tuning.use_speaker_boost = $('tuneBoost').checked;
  tuning.text_normalization = $('t-norm').value;
  const seed = $('t-seed').value.trim();
  tuning.seed = seed === '' ? null : Number(seed);
  return tuning;
}

function fillTuneForm(tuning) {
  for (const key of Object.keys(TUNE_FIELDS)) {
    $(TUNE_FIELDS[key]).value = tuning[key];
    $(TUNE_READOUTS[key]).textContent = Number(tuning[key]).toFixed(2);
  }
  $('tuneBoost').checked = !!tuning.use_speaker_boost;
  $('t-norm').value = tuning.text_normalization || 'auto';
  $('t-seed').value = tuning.seed === null || tuning.seed === undefined ? '' : tuning.seed;
}

function applyModelLimits(d) {
  const speedStyle = d.supportsSpeedAndStyle;
  for (const key of ['style', 'speed']) $(TUNE_FIELDS[key]).disabled = !speedStyle;
  $('styleRow').style.opacity = speedStyle ? '1' : '.5';
  $('speedRow').style.opacity = speedStyle ? '1' : '.5';
  $('t-clone').disabled = !d.supportsCloneStrength;
  $('cloneRow').style.opacity = d.supportsCloneStrength ? '1' : '.5';
  $('tuneNote').textContent = 'Model ' + d.model + '. '
    + (speedStyle ? 'All sliders apply to single-voice speech.' : 'No speed or style control on this model, so those two sliders are off.')
    + (d.supportsCloneStrength ? '' : ' Clone strength applies only to eleven_v4.');
}

function loadTuning() {
  const voice = $('tuneVoice').value;
  fetch('/voice-settings?voice=' + encodeURIComponent(voice))
    .then(r => r.json())
    .then(d => {
      if (d.error) throw new Error(d.error);
      tuneDefaults = d.defaults;
      fillTuneForm(d.tuning);
      applyModelLimits(d);
    })
    .catch(err => showMessage('error', 'Could not load the voice settings: ' + err.message));
}

function loadGlobal() {
  fetch('/global')
    .then(r => r.json())
    .then(d => { $('audioTags').checked = d.audioTags === 'on'; })
    .catch(() => showMessage('error', 'Could not load the delivery-tag setting.'));
}

async function saveGlobal() {
  try {
    const res = await fetch('/global', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ audioTags: $('audioTags').checked ? 'on' : 'off' }) });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || res.statusText);
    showMessage('info', 'Delivery tags are ' + data.audioTags + '. New scripts follow this setting.');
  } catch (err) {
    showMessage('error', 'Save failed: ' + err.message);
  }
}

async function saveTuning() {
  try {
    const res = await fetch('/voice-settings', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ voice: $('tuneVoice').value, tuning: readTuneForm() }) });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || res.statusText);
    showMessage('info', 'Saved the settings for ' + $('tuneVoice').value + '. New conversions use them.');
  } catch (err) {
    showMessage('error', 'Save failed: ' + err.message);
  }
}

async function previewTuning() {
  const button = $('tunePreview');
  button.disabled = true;
  try {
    const res = await fetch('/voice-preview', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ voice: $('tuneVoice').value, tuning: readTuneForm(), text: $('previewText').value }) });
    if (!res.ok) {
      const data = await res.json();
      throw new Error(data.error || res.statusText);
    }
    const audio = $('tuneAudio');
    if (audio.src) URL.revokeObjectURL(audio.src);
    audio.src = URL.createObjectURL(await res.blob());
    audio.hidden = false;
    audio.play().catch(() => {});
  } catch (err) {
    showMessage('error', 'Preview failed: ' + err.message);
  } finally {
    button.disabled = false;
  }
}



const PREVIEW_TEXTS = ${JSON.stringify(PREVIEW_CASES.map(c => c.text))};
$('previewCase').onchange = () => { $('previewText').value = PREVIEW_TEXTS[Number($('previewCase').value)]; };
$('previewCase').value = '1';
$('previewText').value = PREVIEW_TEXTS[1];
$('tuneVoice').onchange = loadTuning;
$('tuneSave').onclick = saveTuning;
$('tunePreview').onclick = previewTuning;
$('tuneReset').onclick = () => { if (tuneDefaults) fillTuneForm(tuneDefaults); };
$('audioTags').onchange = saveGlobal;
let pronRules = [];

function renderPronList() {
  const list = $('pronList');
  list.innerHTML = '';
  pronRules.forEach((r, i) => {
    const row = document.createElement('div');
    row.className = 'pron-row';
    const box = document.createElement('input');
    box.type = 'checkbox';
    box.id = 'pron-ok-' + i;
    box.checked = r.approved;
    box.setAttribute('aria-label', 'Use this spelling in audio');
    box.onchange = () => { pronRules[i].approved = box.checked; renderPronCount(); autoSavePronunciations(); };
    const word = document.createElement('input');
    word.type = 'text';
    word.className = 'pron-edit';
    word.value = r.word;
    word.setAttribute('aria-label', 'Word as written');
    word.onchange = () => {
      const value = word.value.trim();
      if (value === pronRules[i].word) return;
      if (!value || pronRules.some((o, j) => j !== i && o.word.toLowerCase() === value.toLowerCase())) {
        showMessage('error', value ? '"' + value + '" is already in the list.' : 'The word cannot be empty.');
        word.value = pronRules[i].word;
        return;
      }
      pronRules[i].word = value;
      autoSavePronunciations();
    };
    const arrow = document.createElement('span');
    arrow.textContent = '→';
    const say = document.createElement('input');
    say.type = 'text';
    say.className = 'pron-edit';
    say.value = r.say;
    say.setAttribute('aria-label', 'How it is said');
    say.onchange = () => {
      const value = say.value.trim();
      if (value === pronRules[i].say) return;
      if (!value) { showMessage('error', 'How it is said cannot be empty.'); say.value = pronRules[i].say; return; }
      pronRules[i].say = value;
      autoSavePronunciations();
    };
    const play = document.createElement('button');
    play.type = 'button';
    play.className = 'ghost';
    play.textContent = 'Play';
    // Plays what is in the box now, so a tweak can be heard before it is saved.
    play.onclick = () => { say.onchange(); playPronunciation(pronRules[i].say, play); };
    for (const input of [word, say]) {
      input.addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); input.onchange(); if (input === say) play.click(); } });
    }
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.className = 'ghost';
    remove.textContent = 'Remove';
    remove.onclick = () => { stopPronAudio(); pronRules.splice(i, 1); renderPronList(); autoSavePronunciations(); };
    const suggest = document.createElement('button');
    suggest.type = 'button';
    suggest.className = 'ghost';
    suggest.textContent = 'Suggest spellings';
    suggest.onclick = () => suggestSpellings(i, suggest);
    row.append(box, word, arrow, say, play, suggest, remove);
    list.append(row);
  });
  renderPronCount();
}

function renderPronCount() {
  $('pronCount').textContent = pronRules.filter(r => r.approved).length + ' of ' + pronRules.length + ' spellings ticked.';
}

function stopPronAudio() {
  const audio = $('pronAudio');
  audio.pause();
  if (audio.src) URL.revokeObjectURL(audio.src);
  audio.removeAttribute('src');
  audio.hidden = true;
}

async function playPronunciation(say, button) {
  stopPronAudio();
  button.disabled = true;
  try {
    const res = await fetch('/pronunciations/play', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ say: say, speaker1: $('speaker1').value, speaker2: $('speaker2').value }) });
    if (!res.ok) {
      const data = await res.json();
      throw new Error(data.error || res.statusText);
    }
    const audio = $('pronAudio');
    if (audio.src) URL.revokeObjectURL(audio.src);
    audio.src = URL.createObjectURL(await res.blob());
    audio.hidden = false;
    audio.play().catch(() => {});
  } catch (err) {
    showMessage('error', 'Play failed: ' + err.message);
  } finally {
    button.disabled = false;
  }
}

async function suggestSpellings(i, button) {
  const rule = pronRules[i];
  button.disabled = true;
  button.textContent = 'Thinking...';
  try {
    const res = await fetch('/pronunciations/suggest', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ word: rule.word, say: rule.say }) });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || res.statusText);
    const box = $('pronSuggest');
    box.innerHTML = '';
    const head = document.createElement('p');
    head.className = 'hint';
    head.textContent = 'Suggestions for ' + rule.word + '. Play each, then Use the one that sounds right.';
    const close = document.createElement('button');
    close.type = 'button';
    close.className = 'close';
    close.setAttribute('aria-label', 'Close');
    close.textContent = '×';
    close.onclick = () => { box.hidden = true; box.innerHTML = ''; };
    box.append(close, head);
    for (const s of data.suggestions) {
      const row = document.createElement('div');
      row.className = 'pron-row';
      const text = document.createElement('span');
      text.textContent = s.say + (s.why ? '  (' + s.why + ')' : '');
      const play = document.createElement('button');
      play.type = 'button';
      play.className = 'ghost';
      play.textContent = 'Play';
      play.onclick = () => playPronunciation(s.say, play);
      const use = document.createElement('button');
      use.type = 'button';
      use.className = 'ghost';
      use.textContent = 'Use';
      use.onclick = () => {
        const target = pronRules.find(r => r.word === rule.word);
        if (!target) return;
        target.say = s.say;
        target.approved = false;
        box.hidden = true;
        box.innerHTML = '';
        renderPronList();
        autoSavePronunciations();
      };
      row.append(text, play, use);
      box.append(row);
    }
    box.hidden = false;
  } catch (err) {
    showMessage('error', 'Suggestions failed: ' + err.message);
  } finally {
    button.disabled = false;
    button.textContent = 'Suggest spellings';
  }
}

function loadPronunciations() {
  return fetch('/pronunciations')
    .then(r => r.json())
    .then(d => { if (d.error) throw new Error(d.error); pronRules = d.rules; pronLoaded = true; renderPronList(); })
    .catch(err => showMessage('error', 'Could not load the pronunciations: ' + err.message));
}

let pronSaveTimer = null;
function autoSavePronunciations() {
  // Nothing is saved until the list has loaded, so an empty list can never overwrite saved spellings.
  if (!pronLoaded) return;
  clearTimeout(pronSaveTimer);
  pronSaveTimer = setTimeout(savePronunciations, 400);
}

// Returns true when a typed spelling was added. A half-filled pair is an error; empty fields are not.
function addTypedSpelling(requireBoth) {
  const word = $('pronWord').value.trim();
  const say = $('pronSay').value.trim();
  if (!word && !say && !requireBoth) return false;
  if (!word || !say) { showMessage('error', 'Enter both the word and how it is said.'); (word ? $('pronSay') : $('pronWord')).focus(); return null; }
  const existing = pronRules.find(r => r.word.toLowerCase() === word.toLowerCase());
  if (existing) {
    if (existing.say === say) { showMessage('error', '"' + word + '" is already in the list with that spelling.'); return null; }
    existing.say = say;
    existing.approved = false;
  } else {
    pronRules.push({ word: word, say: say, approved: false });
  }
  $('pronWord').value = '';
  $('pronSay').value = '';
  $('pronWord').focus();
  renderPronList();
  return true;
}

$('pronAdd').onclick = () => { if (addTypedSpelling(true)) savePronunciations(); };
for (const id of ['pronWord', 'pronSay']) {
  $(id).addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); $('pronAdd').click(); } });
}

async function savePronunciations(event) {
  if (!pronLoaded) { showMessage('error', 'The pronunciation list has not loaded yet, so nothing was saved. Reload the page and try again.'); return; }
  clearTimeout(pronSaveTimer);
  if (event && addTypedSpelling(false) === null) return;
  const button = $('pronSave');
  button.disabled = true;
  try {
    const res = await fetch('/pronunciations', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ rules: pronRules }) });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || res.statusText);
    pronRules = data.rules;
    renderPronList();
    const unticked = data.rules.length - data.approved;
    showMessage('info', 'Saved ' + data.rules.length + ' spelling(s). ' + data.approved + ' ticked and used in audio.' + (unticked > 0 ? ' ' + unticked + ' unticked: press Play, then tick each one that sounds right.' : ''));
  } catch (err) {
    showMessage('error', 'Save failed: ' + err.message);
  } finally {
    button.disabled = false;
  }
}

$('pronSave').onclick = savePronunciations;
loadPronunciations();
for (const key of Object.keys(TUNE_FIELDS)) {
  $(TUNE_FIELDS[key]).addEventListener('input', () => { $(TUNE_READOUTS[key]).textContent = Number($(TUNE_FIELDS[key]).value).toFixed(2); });
}

(async () => {
  loadLibrary();
  try {
    const res = await fetch('/jobs/active');
    if (res.ok) { const job = await res.json(); if (job && job.id) { go.disabled = true; poll(job.id); } }
  } catch {}
})();
</script>
</body>
</html>`;

function sendJson(res: http.ServerResponse, code: number, body: unknown) {
  res.writeHead(code, { 'Content-Type': 'application/json' });
  res.end(JSON.stringify(body));
}

function readBody(req: http.IncomingMessage): Promise<Buffer> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    let size = 0;
    req.on('data', (c: Buffer) => {
      size += c.length;
      if (size > MAX_UPLOAD_BYTES) {
        reject(new Error('Upload exceeds 50 MB'));
        req.destroy();
        return;
      }
      chunks.push(c);
    });
    req.on('end', () => resolve(Buffer.concat(chunks)));
    req.on('error', reject);
  });
}

function trackProgress(job: Job, msg: string) {
  console.log(msg);
  job.log.push(msg);
  const step = msg.match(/^([1-4])️?⃣/u);
  if (step) { job.step = Number(step[1]); job.sectionsDone = 0; }
  const total = msg.match(/of (\d+) sections/);
  if (total) job.sectionsTotal = Number(total[1]);
  const sec = msg.match(/Section (\d+)\/(\d+)/);
  if (sec) { job.sectionsDone = Number(sec[1]); job.sectionsTotal = Number(sec[2]); }
  const script = msg.match(/Script (\d+)\/(\d+)/);
  if (script) { job.sectionsDone = Number(script[1]); job.sectionsTotal = Number(script[2]); }
}

async function runJob(job: Job, inputPath: string, presentation: Presentation) {
  try {
    const abort = new AbortController();
    activeAbort = abort;
    const result = await processPdf(inputPath, config.outputDir, job.mode, msg => trackProgress(job, msg), presentation, abort.signal);
    const file = path.basename(result.outputPath);
    job.result = {
      url: '/output/' + encodeURIComponent(file),
      file,
      sections: result.sectionCount,
      durationSeconds: result.durationSeconds,
      sizeBytes: result.sizeBytes,
    };
    job.status = 'done';
  } catch (err) {
    if (activeAbort?.signal.aborted) {
      job.log.push('Stopped by user.');
      job.status = 'cancelled';
    } else {
      job.error = err instanceof Error ? err.message : String(err);
      job.log.push('ERROR: ' + job.error);
      job.status = 'failed';
    }
  } finally {
    job.finishedAt = Date.now();
    activeJob = null;
    activeAbort = null;
  }
}

function voiceLabel(id: string): string {
  return id.split('_').map(w => w.charAt(0).toUpperCase() + w.slice(1)).join(' ');
}

function voiceOptions(selected: string): string {
  return Object.keys(VOICE_IDS)
    .map(v => `<option value="${v}"${v === selected ? ' selected' : ''}>${voiceLabel(v)}</option>`)
    .join('');
}

function handleSettingsGet(url: URL, res: http.ServerResponse) {
  let mode: Mode;
  try {
    mode = parseMode(url.searchParams.get('mode') || '');
  } catch (err) {
    return sendJson(res, 400, { error: err instanceof Error ? err.message : String(err) });
  }
  sendJson(res, 200, readSettings(mode));
}

async function handleSettingsPost(req: http.IncomingMessage, res: http.ServerResponse) {
  let body: Buffer;
  try {
    body = await readBody(req);
  } catch (err) {
    return sendJson(res, 413, { error: err instanceof Error ? err.message : String(err) });
  }
  let data: { mode?: unknown; intro?: unknown; outro?: unknown };
  try {
    data = JSON.parse(body.toString('utf-8'));
  } catch {
    return sendJson(res, 400, { error: 'Send the settings as JSON.' });
  }
  let mode: Mode;
  try {
    mode = parseMode(String(data.mode || ''));
  } catch (err) {
    return sendJson(res, 400, { error: err instanceof Error ? err.message : String(err) });
  }
  if (typeof data.intro !== 'string' || typeof data.outro !== 'string') {
    return sendJson(res, 400, { error: 'Introduction and outroduction must be text.' });
  }
  if (data.intro.length > MAX_TEXT_CHARS || data.outro.length > MAX_TEXT_CHARS) {
    return sendJson(res, 400, { error: `Keep each text under ${MAX_TEXT_CHARS} characters.` });
  }
  writeSettings(mode, data.intro, data.outro);
  sendJson(res, 200, readSettings(mode));
}

const MAX_PREVIEW_CHARS = 1000;
const DEFAULT_PREVIEW = 'This is how I will sound when I read your audiobook. I keep a steady pace through the main ideas, pause at the end of each section, and slow down for numbers and names. Listen for warmth, clarity, and whether the voice still sounds natural over a longer passage, not only in one short sentence.';

function voiceNameFrom(value: unknown): string {
  const name = String(value || '').toLowerCase();
  if (!VOICE_IDS[name]) throw new Error(`Unknown voice "${value}".`);
  return name;
}

function supportsSpeedAndStyle(): boolean {
  return Object.keys(voiceSettingsFor(ttsModel(), DEFAULT_TUNING)).includes('speed');
}

function handleVoiceSettingsGet(url: URL, res: http.ServerResponse) {
  let voice: string;
  try {
    voice = voiceNameFrom(url.searchParams.get('voice'));
  } catch (err) {
    return sendJson(res, 400, { error: err instanceof Error ? err.message : String(err) });
  }
  try {
    sendJson(res, 200, {
      voice,
      tuning: tuningOf(voice, readTunings()),
      defaults: DEFAULT_TUNING,
      ranges: TUNING_RANGES,
      model: ttsModel(),
      supportsSpeedAndStyle: supportsSpeedAndStyle(),
      supportsCloneStrength: ttsModel() === 'eleven_v4',
    });
  } catch (err) {
    sendJson(res, 500, { error: err instanceof Error ? err.message : String(err) });
  }
}

async function readJson(req: http.IncomingMessage): Promise<Record<string, unknown>> {
  const body = await readBody(req);
  try {
    return JSON.parse(body.toString('utf-8'));
  } catch {
    throw new Error('Send the request as JSON.');
  }
}

async function handleVoiceSettingsPost(req: http.IncomingMessage, res: http.ServerResponse) {
  try {
    const data = await readJson(req);
    const voice = voiceNameFrom(data.voice);
    const tuning = validateTuning(data.tuning);
    writeTuning(voice, tuning);
    sendJson(res, 200, { voice, tuning });
  } catch (err) {
    sendJson(res, 400, { error: err instanceof Error ? err.message : String(err) });
  }
}

async function handleVoicePreview(req: http.IncomingMessage, res: http.ServerResponse) {
  try {
    const data = await readJson(req);
    if (voiceServerId() === 'heygen') {
      const text = typeof data.text === 'string' && data.text.trim() ? data.text.trim() : DEFAULT_PREVIEW;
      const audio = await synthesizeHeyGen(text, String(data.voice || ''));
      res.writeHead(200, { 'Content-Type': 'audio/mpeg', 'Content-Length': audio.length });
      return void res.end(audio);
    }
    const voice = voiceNameFrom(data.voice);
    const tuning = validateTuning(data.tuning);
    const text = typeof data.text === 'string' && data.text.trim() ? data.text.trim() : DEFAULT_PREVIEW;
    if (text.length > MAX_PREVIEW_CHARS) throw new Error(`Keep the preview under ${MAX_PREVIEW_CHARS} characters.`);
    const audio = await new ElevenLabsTTS().synthesize(text, { pdfPath: '', outputPath: '', voiceProvider: 'elevenlabs', voice }, { tuning });
    res.writeHead(200, { 'Content-Type': 'audio/mpeg', 'Content-Length': audio.length });
    res.end(audio);
  } catch (err) {
    sendJson(res, 400, { error: err instanceof Error ? err.message : String(err) });
  }
}

function handlePronunciationGet(res: http.ServerResponse) {
  sendJson(res, 200, { rules: currentRules() });
}

async function handlePronunciationPost(req: http.IncomingMessage, res: http.ServerResponse) {
  try {
    const data = await readJson(req);
    const rules = validateRules(data.rules);
    const apiKey = process.env.ELEVENLABS_API_KEY;
    if (!apiKey) throw new Error('ELEVENLABS_API_KEY is not set.');
    const locator = await saveRules(rules, apiKey);
    sendJson(res, 200, { rules, version_id: locator?.version_id ?? null, approved: rules.filter(r => r.approved).length });
  } catch (err) {
    sendJson(res, 400, { error: err instanceof Error ? err.message : String(err) });
  }
}

const pronPlayCache = new Map<string, Buffer>();

// The same spelling, voice, tuning and model always return the same audio: the seed is derived from them and the take is kept for repeat presses.
async function pronunciationTake(say: string, voice: string): Promise<Buffer> {
  const tuning = tuningOf(voice, readTunings());
  const model = ttsModel();
  const key = createHash('sha256').update(JSON.stringify({ say, voice, model, tuning })).digest('hex');
  const cached = pronPlayCache.get(key) ?? readTakeFile(key);
  if (cached) { pronPlayCache.set(key, cached); return cached; }
  const seed = parseInt(key.slice(0, 8), 16);
  const text = `${say}. We use ${say} every day.`;
  const audio = await new ElevenLabsTTS().synthesize(text, { pdfPath: '', outputPath: '', voiceProvider: 'elevenlabs', voice }, { tuning: { ...tuning, seed } });
  pronPlayCache.set(key, audio);
  writeTakeFile(key, audio);
  return audio;
}

// Takes are kept on disk too, so a restart does not replace a take the owner already listened to and approved.
const TAKE_DIR = path.join(process.cwd(), '.cache', 'pronunciation-takes');

function readTakeFile(key: string): Buffer | undefined {
  const file = path.join(TAKE_DIR, `${key}.mp3`);
  return fs.existsSync(file) ? fs.readFileSync(file) : undefined;
}

function writeTakeFile(key: string, audio: Buffer): void {
  fs.mkdirSync(TAKE_DIR, { recursive: true });
  fs.writeFileSync(path.join(TAKE_DIR, `${key}.mp3`), audio);
}

const SUGGEST_PROMPT = (word: string, say: string) => `A text-to-speech voice mispronounces the term "${word}". It is currently respelled as "${say}".
Write 4 alternative respellings that an English text-to-speech voice will read correctly and the same way every time. Rules for a good respelling:
- Use ordinary English words and syllables that have only one common reading, separated by spaces or hyphens.
- Spell out letters of an acronym as words ("ess", "em", "ell", "vee") so they are not read as a word.
- Write the stressed syllable in capitals.
- Avoid letter groups that English reads more than one way (for example "ough", "ea", a lone "c").
For each, add a short reason. Return ONLY a JSON array like [{"say": "...", "why": "..."}].`;

async function handlePronunciationSuggest(req: http.IncomingMessage, res: http.ServerResponse) {
  try {
    const data = await readJson(req);
    const word = typeof data.word === 'string' ? data.word.trim() : '';
    const say = typeof data.say === 'string' ? data.say.trim() : '';
    if (!word || word.length > 100) throw new Error('Enter the word to get suggestions for.');
    const raw = await complete(SUGGEST_PROMPT(word, say || word), 2000);
    const start = raw.indexOf('[');
    const end = raw.lastIndexOf(']');
    if (start < 0 || end < 0) throw new Error('The language model did not return suggestions.');
    const parsed = JSON.parse(raw.slice(start, end + 1)) as { say?: unknown; why?: unknown }[];
    const suggestions = parsed
      .filter(s => typeof s.say === 'string' && s.say.trim() && s.say.length <= 200)
      .map(s => ({ say: String(s.say).trim(), why: typeof s.why === 'string' ? s.why.trim() : '' }))
      .slice(0, 4);
    if (suggestions.length === 0) throw new Error('The language model did not return suggestions.');
    sendJson(res, 200, { suggestions });
  } catch (err) {
    sendJson(res, 400, { error: err instanceof Error ? err.message : String(err) });
  }
}

async function handlePronunciationPlay(req: http.IncomingMessage, res: http.ServerResponse) {
  try {
    const data = await readJson(req);
    const say = typeof data.say === 'string' ? data.say.trim() : '';
    if (!say || say.length > 200) throw new Error('Enter the spelling to play, up to 200 characters.');
    if (voiceServerId() !== 'elevenlabs') throw new Error('Play uses ElevenLabs. Choose ElevenLabs as the voice server to hear spellings.');
    const voices = [voiceNameFrom(data.speaker1 || DEFAULT_VOICES.speaker1), voiceNameFrom(data.speaker2 || DEFAULT_VOICES.speaker2)];
    const takes: Buffer[] = [];
    for (const voice of voices) takes.push(await pronunciationTake(say, voice));
    const audio = Buffer.concat(takes);
    res.writeHead(200, { 'Content-Type': 'audio/mpeg', 'Content-Length': audio.length });
    res.end(audio);
  } catch (err) {
    sendJson(res, 400, { error: err instanceof Error ? err.message : String(err) });
  }
}

function handleGlobalGet(res: http.ServerResponse) {
  sendJson(res, 200, { audioTags: audioTagsEnabled() ? 'on' : 'off', model: ttsModel() });
}

async function handleGlobalPost(req: http.IncomingMessage, res: http.ServerResponse) {
  try {
    const data = await readJson(req);
    if (data.audioTags !== 'on' && data.audioTags !== 'off') throw new Error('audioTags must be on or off.');
    setEnvValue('AUDIO_TAGS', data.audioTags);
    process.env.AUDIO_TAGS = data.audioTags;
    sendJson(res, 200, { audioTags: data.audioTags });
  } catch (err) {
    sendJson(res, 400, { error: err instanceof Error ? err.message : String(err) });
  }
}

function handleLlmGet(res: http.ServerResponse) {
  const current = llmProvider();
  sendJson(res, 200, {
    provider: current.id,
    model: llmModel(),
    providers: LLM_PROVIDERS.map(p => ({
      id: p.id,
      label: p.label,
      keyRequired: p.keyRequired,
      keyStored: p.keyVar ? keyFor(p) !== '' : null,
      hasBase: !!p.baseVar,
      baseUrl: p.baseVar ? baseUrlFor(p) : '',
    })),
  });
}

async function handleLlmModels(req: http.IncomingMessage, res: http.ServerResponse) {
  try {
    const data = await readJson(req);
    const provider = providerInfo(String(data.provider || ''));
    const apiKey = typeof data.apiKey === 'string' ? data.apiKey : undefined;
    const baseUrl = typeof data.baseUrl === 'string' ? data.baseUrl : undefined;
    const models = await listModels(provider.id, apiKey, baseUrl);
    sendJson(res, 200, { models });
  } catch (err) {
    sendJson(res, 400, { error: err instanceof Error ? err.message : String(err) });
  }
}

async function handleLlmPost(req: http.IncomingMessage, res: http.ServerResponse) {
  try {
    const data = await readJson(req);
    const provider = providerInfo(String(data.provider || ''));
    const model = typeof data.model === 'string' ? data.model.trim() : '';
    if (!model) throw new Error('Choose a model.');
    const keyAfterSave = typeof data.apiKey === 'string' && data.apiKey.trim() ? data.apiKey.trim() : keyFor(provider);
    if (provider.keyRequired && !keyAfterSave) throw new Error(`Enter a ${provider.label} key before saving.`);
    if (typeof data.apiKey === 'string' && data.apiKey.trim() && provider.keyVar) {
      const value = data.apiKey.trim();
      setEnvValue(provider.keyVar, value);
      process.env[provider.keyVar] = value;
    }
    if (typeof data.baseUrl === 'string' && provider.baseVar) {
      const value = data.baseUrl.trim();
      setEnvValue(provider.baseVar, value);
      process.env[provider.baseVar] = value;
    }
    setEnvValue('LLM_PROVIDER', provider.id);
    setEnvValue('LLM_MODEL', model);
    process.env.LLM_PROVIDER = provider.id;
    process.env.LLM_MODEL = model;
    sendJson(res, 200, { provider: provider.id, model });
  } catch (err) {
    sendJson(res, 400, { error: err instanceof Error ? err.message : String(err) });
  }
}

async function voiceChoices(): Promise<{ voices: { id: string; name: string }[]; error: string | null }> {
  if (voiceServerId() === 'heygen') {
    try {
      const list = await listHeyGenVoices();
      return { voices: list.map(v => ({ id: v.id, name: v.name })), error: list.length ? null : 'HeyGen returned no voices for this key.' };
    } catch (err) {
      return { voices: [], error: err instanceof Error ? err.message : String(err) };
    }
  }
  return { voices: Object.keys(VOICE_IDS).map(id => ({ id, name: voiceLabel(id) })), error: null };
}

async function handleVoiceGet(res: http.ServerResponse) {
  let current: string;
  try {
    current = voiceServerId();
  } catch {
    current = String(process.env.VOICE_PROVIDER || 'elevenlabs');
  }
  const choices = await voiceChoices();
  sendJson(res, 200, {
    provider: current,
    providers: VOICE_SERVERS.map(v => ({
      id: v.id,
      label: v.label,
      unavailable: v.unavailable,
      keyStored: v.keyVar ? !!(process.env[v.keyVar] ?? '').trim() : null,
    })),
    voices: choices.voices,
    error: choices.error,
  });
}

async function handleVoicePost(req: http.IncomingMessage, res: http.ServerResponse) {
  try {
    const data = await readJson(req);
    const id = String(data.provider || '');
    const info = VOICE_SERVERS.find(v => v.id === id);
    if (!info) throw new Error(`Unknown voice server "${id}".`);
    if (info.unavailable) throw new Error(`${info.label} cannot be the voice server: ${info.unavailable}`);
    if (id === 'heygen') {
      const typed = typeof data.apiKey === 'string' ? data.apiKey.trim() : '';
      if (typed) {
        setEnvValue('HEYGEN_API_KEY', typed);
        process.env.HEYGEN_API_KEY = typed;
      }
      if (!heygenKey()) throw new Error('Enter the HeyGen key before saving.');
    }
    if (id === 'elevenlabs' && !(process.env.ELEVENLABS_API_KEY ?? '').trim()) {
      throw new Error('ELEVENLABS_API_KEY is not set. Enter it in .env first.');
    }
    setEnvValue('VOICE_PROVIDER', id);
    process.env.VOICE_PROVIDER = id;
    sendJson(res, 200, { provider: id });
  } catch (err) {
    sendJson(res, 400, { error: err instanceof Error ? err.message : String(err) });
  }
}

async function handleConvert(req: http.IncomingMessage, res: http.ServerResponse) {
  if (activeJob) return sendJson(res, 409, { error: `A conversion of ${activeJob.file} is already running. Wait for it to finish.` });

  const rawName = decodeURIComponent(String(req.headers['x-filename'] || ''));
  const baseName = path.basename(rawName).replace(/[^A-Za-z0-9._ -]/g, '_');
  if (!/\.pdf$/i.test(baseName)) return sendJson(res, 400, { error: 'Upload a .pdf file.' });

  let mode: Mode;
  try {
    mode = parseMode(String(req.headers['x-mode'] || ''));
  } catch (err) {
    return sendJson(res, 400, { error: err instanceof Error ? err.message : String(err) });
  }

  const speaker1 = String(req.headers['x-speaker1'] || DEFAULT_VOICES.speaker1);
  const speaker2 = String(req.headers['x-speaker2'] || DEFAULT_VOICES.speaker2);
  if (voiceServerId() === 'heygen') {
    if (!speaker1 || !speaker2) return sendJson(res, 400, { error: 'Choose a voice for Speaker 1 and Speaker 2.' });
  } else if (!VOICE_IDS[speaker1] || !VOICE_IDS[speaker2]) {
    return sendJson(res, 400, { error: 'Choose a voice for Speaker 1 and Speaker 2.' });
  }

  let body: Buffer;
  try {
    body = await readBody(req);
  } catch (err) {
    return sendJson(res, 413, { error: err instanceof Error ? err.message : String(err) });
  }
  if (body.length < 5 || body.subarray(0, 5).toString('latin1') !== '%PDF-') {
    return sendJson(res, 400, { error: 'File is not a PDF.' });
  }
  if (activeJob) return sendJson(res, 409, { error: `A conversion of ${(activeJob as Job).file} is already running.` });

  const inputPath = path.join(config.inputDir, baseName);
  fs.writeFileSync(inputPath, body);
  const texts = readSettings(mode);
  const presentation: Presentation = { voices: { speaker1, speaker2 }, intro: texts.intro, outro: texts.outro };
  const job: Job = {
    id: randomUUID(), file: baseName, mode, status: 'running', step: 0,
    sectionsDone: 0, sectionsTotal: 0, log: [], startedAt: Date.now(),
  };
  jobs.set(job.id, job);
  activeJob = job;
  void runJob(job, inputPath, presentation);
  sendJson(res, 202, { id: job.id });
}

function handleLibrary(res: http.ServerResponse) {
  const items = fs.readdirSync(config.outputDir)
    .filter(f => /\.mp3$/i.test(f))
    .map(f => {
      const st = fs.statSync(path.join(config.outputDir, f));
      return { file: f, url: '/output/' + encodeURIComponent(f), sizeBytes: st.size, modified: st.mtimeMs };
    })
    .sort((a, b) => b.modified - a.modified);
  sendJson(res, 200, items);
}

function handleOutputDelete(res: http.ServerResponse, name: string) {
  const file = path.basename(name);
  const full = path.join(config.outputDir, file);
  if (!/\.mp3$/i.test(file) || !fs.existsSync(full)) return sendJson(res, 404, { error: 'Not found' });
  fs.unlinkSync(full);
  sendJson(res, 200, { deleted: file });
}

function handleOutput(req: http.IncomingMessage, res: http.ServerResponse, name: string, download: boolean) {
  const file = path.basename(name);
  const full = path.join(config.outputDir, file);
  if (!/\.mp3$/i.test(file) || !fs.existsSync(full)) return sendJson(res, 404, { error: 'Not found' });
  const size = fs.statSync(full).size;
  const headers: http.OutgoingHttpHeaders = { 'Content-Type': 'audio/mpeg', 'Accept-Ranges': 'bytes' };
  if (download) headers['Content-Disposition'] = `attachment; filename="${file.replace(/"/g, '')}"`;

  const range = /^bytes=(\d*)-(\d*)$/.exec(String(req.headers.range || ''));
  if (range && (range[1] || range[2])) {
    let start = range[1] ? Number(range[1]) : size - Number(range[2]);
    let end = range[1] && range[2] ? Number(range[2]) : size - 1;
    start = Math.max(0, start);
    end = Math.min(end, size - 1);
    if (start > end) {
      res.writeHead(416, { 'Content-Range': `bytes */${size}` });
      return res.end();
    }
    res.writeHead(206, { ...headers, 'Content-Range': `bytes ${start}-${end}/${size}`, 'Content-Length': end - start + 1 });
    return fs.createReadStream(full, { start, end }).pipe(res);
  }
  res.writeHead(200, { ...headers, 'Content-Length': size });
  fs.createReadStream(full).pipe(res);
}

const server = http.createServer((req, res) => {
  const url = new URL(req.url || '/', `http://localhost:${PORT}`);
  if (req.method === 'GET' && url.pathname === '/') {
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    return res.end(PAGE);
  }
  if (req.method === 'POST' && url.pathname === '/convert') return void handleConvert(req, res);
  if (req.method === 'GET' && url.pathname === '/library') return handleLibrary(res);
  if (req.method === 'GET' && url.pathname === '/settings') return handleSettingsGet(url, res);
  if (req.method === 'GET' && url.pathname === '/voice-settings') return handleVoiceSettingsGet(url, res);
  if (req.method === 'POST' && url.pathname === '/voice-settings') return void handleVoiceSettingsPost(req, res);
  if (req.method === 'POST' && url.pathname === '/voice-preview') return void handleVoicePreview(req, res);
  if (req.method === 'GET' && url.pathname === '/pronunciations') return handlePronunciationGet(res);
  if (req.method === 'POST' && url.pathname === '/pronunciations') return void handlePronunciationPost(req, res);
  if (req.method === 'POST' && url.pathname === '/pronunciations/play') return void handlePronunciationPlay(req, res);
  if (req.method === 'POST' && url.pathname === '/pronunciations/suggest') return void handlePronunciationSuggest(req, res);
  if (req.method === 'GET' && url.pathname === '/global') return handleGlobalGet(res);
  if (req.method === 'POST' && url.pathname === '/global') return void handleGlobalPost(req, res);
  if (req.method === 'GET' && url.pathname === '/llm') return handleLlmGet(res);
  if (req.method === 'GET' && url.pathname === '/voice') return void handleVoiceGet(res);
  if (req.method === 'POST' && url.pathname === '/voice') return void handleVoicePost(req, res);
  if (req.method === 'POST' && url.pathname === '/llm/models') return void handleLlmModels(req, res);
  if (req.method === 'POST' && url.pathname === '/llm') return void handleLlmPost(req, res);
  if (req.method === 'POST' && url.pathname === '/settings') return void handleSettingsPost(req, res);
  if (req.method === 'POST' && url.pathname === '/jobs/stop') {
    if (!activeJob || !activeAbort) return sendJson(res, 409, { error: 'No conversion is running.' });
    activeJob.log.push('Stopping after the current step...');
    activeAbort.abort();
    return sendJson(res, 200, { id: activeJob.id });
  }
  if (req.method === 'GET' && url.pathname === '/jobs/active') return sendJson(res, 200, activeJob);
  if (req.method === 'GET' && url.pathname.startsWith('/jobs/')) {
    const job = jobs.get(url.pathname.slice('/jobs/'.length));
    return job ? sendJson(res, 200, job) : sendJson(res, 404, { error: 'Job not found' });
  }
  if (req.method === 'GET' && url.pathname.startsWith('/output/')) {
    return handleOutput(req, res, decodeURIComponent(url.pathname.slice('/output/'.length)), url.searchParams.has('download'));
  }
  if (req.method === 'DELETE' && url.pathname.startsWith('/output/')) {
    return handleOutputDelete(res, decodeURIComponent(url.pathname.slice('/output/'.length)));
  }
  sendJson(res, 404, { error: 'Not found' });
});

server.listen(PORT, () => {
  console.log(`PDF to Audiobook running at http://localhost:${PORT}`);
});
