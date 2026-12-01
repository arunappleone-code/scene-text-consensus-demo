// Local development keeps the API on port 8000.  A public tunnel serves the
// frontend and API from one hostname, with /api routed to the backend.
const isLocal = ['127.0.0.1', 'localhost', '::1'].includes(location.hostname);
const API = window.SCENE_TEXT_API || (isLocal ? `${location.protocol}//${location.hostname}:8000` : location.origin);
const $ = id => document.getElementById(id);
const input = $('image'), drop = $('drop'), run = $('run'), fileName = $('fileName');
let file = null, job = null, result = null;
input.onchange = () => { file = input.files[0] || null; fileName.textContent = file ? file.name : 'Choose an image'; run.disabled = !file; };
['dragenter','dragover'].forEach(e => drop.addEventListener(e, x => { x.preventDefault(); drop.classList.add('drag'); }));
['dragleave','drop'].forEach(e => drop.addEventListener(e, x => { x.preventDefault(); drop.classList.remove('drag'); }));
drop.addEventListener('drop', e => { file = e.dataTransfer.files[0]; if (file && file.type.startsWith('image/')) { fileName.textContent = file.name; run.disabled = false; } });
function headers(extra = {}) { return { ...extra }; }
function setProgress(data) { $('progressCard').classList.remove('hidden'); $('status').textContent = data.status || 'Working'; const p = data.progress || {}; const pct = p.total ? Math.round(100 * p.done / p.total) : data.status === 'completed' ? 100 : 8; $('bar').style.width = pct + '%'; $('message').textContent = p.message || 'Queued'; $('eta').textContent = p.eta_seconds ? `${Math.ceil(p.eta_seconds)}s remaining` : ''; }
async function waitForJob() { while (true) { const r = await fetch(`${API}/api/jobs/${job}`, { headers: headers() }); if (!r.ok) throw Error(await r.text()); const d = await r.json(); setProgress(d); if (['completed','failed','interrupted'].includes(d.status)) return d; await new Promise(x => setTimeout(x, 1600)); } }
function artifact(name) { return `${API}/api/jobs/${job}/files/${encodeURIComponent(name)}`; }
async function artifactBlob(name) { const r = await fetch(artifact(name), { headers: headers() }); if (!r.ok) throw Error(`Could not load ${name}: ${await r.text()}`); return URL.createObjectURL(await r.blob()); }
async function uploadBlob(source) { const maxPixels = 12000000; if (!('createImageBitmap' in window)) return source; const bitmap = await createImageBitmap(source); if (bitmap.width * bitmap.height <= maxPixels) { bitmap.close(); return source; } const scale = Math.sqrt(maxPixels / (bitmap.width * bitmap.height)); const canvas = document.createElement('canvas'); canvas.width = Math.max(1, Math.floor(bitmap.width * scale)); canvas.height = Math.max(1, Math.floor(bitmap.height * scale)); canvas.getContext('2d').drawImage(bitmap, 0, 0, canvas.width, canvas.height); bitmap.close(); return await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.95)); }
async function downloadResults(event) { event.preventDefault(); const url = await artifactBlob('results.zip'); const a = document.createElement('a'); a.href = url; a.download = 'scene_text_results.zip'; a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000); }
async function draw(data) {
  result = data.result; const s = result.summary; $('results').classList.remove('hidden'); $('resultTitle').textContent = `${s.width} x ${s.height} | ${s.ocr_engine}`; $('download').onclick = downloadResults;
  try { $('agreement').src = await artifactBlob('agreement_colour.png'); } catch (e) { $('agreement').alt = e.message; }
  const tabs = $('tabs'), grid = $('consensus'), text = $('text'); tabs.innerHTML = ''; grid.innerHTML = '';
  async function select(k) {
    tabs.querySelectorAll('button').forEach(b => b.classList.toggle('active', b.dataset.k === String(k))); grid.innerHTML = '';
    const names = [`C${k}_mask.png`, `C${k}_OCR_input.png`, `C${k}_recognition.png`];
    for (const [label, name] of [['Consensus mask', names[0]], ['OCR input', names[1]], ['Recognition', names[2]]]) { const f = document.createElement('figure'); const img = document.createElement('img'); img.alt = label; f.append(img); const cap = document.createElement('figcaption'); cap.textContent = label; f.append(cap); grid.append(f); artifactBlob(name).then(url => { img.src = url; }).catch(e => { img.alt = e.message; }); }
    const rows = (result.recognition || {})[`C${k}`] || []; text.textContent = rows.length ? rows.map((r, i) => `${i + 1}. ${r.text || '(no text)'}  [${r.script}; ${r.status}]`).join('\n') : 'No OCR regions at this threshold.';
  }
  for (let k = 1; k <= 4; k++) { const b = document.createElement('button'); b.textContent = `C${k} | ${(s.consensus_pixels[`C${k}`] || 0).toLocaleString()} px`; b.dataset.k = k; b.onclick = () => select(k); tabs.append(b); }
  await select(2);
}
run.onclick = async () => { if (!file) return; run.disabled = true; try { const body = await uploadBlob(file); const r = await fetch(`${API}/api/jobs?engine=${$('engine').value}&version=${$('version').value}`, { method: 'POST', headers: headers({ 'Content-Type': 'application/octet-stream' }), body }); if (!r.ok) throw Error(await r.text()); job = (await r.json()).id; const d = await waitForJob(); if (d.status !== 'completed') throw Error(d.error || 'Job failed'); await draw(d); } catch (e) { alert(e.message); } finally { run.disabled = false; } };
