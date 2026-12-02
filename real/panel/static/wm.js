// The world-model card (wmdata.py): record, markers, command programs, action noise.
// Its own requests (/api/wm/...), its own card at the bottom of the side column.
const $ = (id) => document.getElementById(id);
let W = {};
let busy = false;

async function wm(path, body) {
  try {
    const r = await fetch('/api/wm/' + path, {
      method: body ? 'POST' : 'GET',
      headers: { 'Content-Type': 'application/json' },
      body: body ? JSON.stringify(body) : undefined,
    });
    const j = await r.json();
    if (body && !j.ok) note(j.msg, true);
    return j;
  } catch (e) {
    return { ok: false };
  }
}
let noteTimer = null;
function note(text, bad) {
  const n = $('wm-note');
  n.textContent = text;
  n.className = 'wm-note' + (bad ? ' bad' : '');
  clearTimeout(noteTimer);
  noteTimer = setTimeout(() => (n.textContent = ''), 4000);
}

function build() {
  const side = document.querySelector('aside.side');
  if (!side) return;
  const card = document.createElement('section');
  card.className = 'card wm';
  card.id = 'wm-card';
  card.innerHTML = `
    <div class="card-title">World-model data <span class="badge" id="wm-badge">off</span>
      <span class="sub" id="wm-file"></span></div>
    <div class="wm-rec">
      <button class="btn" id="wm-record"><i class="rec-dot"></i>Record</button>
      <div class="wm-count" id="wm-count">every tick of the policy, its own file</div>
    </div>
    <div class="wm-marks">
      <button class="wm-mark" data-kind="flick" title="Press right after you push the palm (F)"><b>👉 Flick</b><small>just pushed it · F</small></button>
      <button class="wm-mark" data-kind="handled" title="On while you handle the hand, off when you let go (H)"><b>✋ Moving it</b><small>by hand · H</small></button>
      <button class="wm-mark" data-kind="bad" title="Drop the segment since the last split (B)"><b>✖ Bad</b><small>drop this part · B</small></button>
    </div>
    <div class="wm-prog">
      <select id="wm-program"></select>
      <button class="btn" id="wm-go">Start</button>
    </div>
    <div class="wm-step" id="wm-step"></div>
    <div class="wm-bar"><div id="wm-bar"></div></div>
    <div class="wm-noise"><span class="sub">action noise</span>
      <select id="wm-sigma"></select><span class="sub" id="wm-noise-why"></span></div>
    <div class="wm-note" id="wm-note"></div>`;
  side.appendChild(card);
  $('wm-record').onclick = () => wm('record', { on: !W.recording }).then((j) => j.ok && note(j.msg));
  card.querySelectorAll('.wm-mark').forEach((b) => (b.onclick = () => mark(b.dataset.kind)));
  $('wm-go').onclick = () => {
    if (W.program) return wm('program', { stop: true });
    const name = $('wm-program').value;
    if (!name) return note('pick a program', true);
    wm('program', { name }).then((j) => j.ok && note(j.msg));
  };
  $('wm-sigma').onchange = (e) => {
    wm('noise', { sigma: parseFloat(e.target.value) });
    e.target.blur();
  };
  addEventListener('keydown', (e) => {
    if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT' || e.repeat) return;
    const k = { f: 'flick', h: 'handled', b: 'bad' }[e.key.toLowerCase()];
    if (k && W.recording) mark(k);
  });
}

function mark(kind) {
  if (!W.recording) return note('record first', true);
  wm('mark', { kind }).then((j) => j.ok && note(j.msg));
  const b = document.querySelector(`.wm-mark[data-kind="${kind}"]`);
  if (b) { b.classList.add('flash'); setTimeout(() => b.classList.remove('flash'), 300); }
}

function options(sel, items, keep) {
  const html = items.map(([v, t]) => `<option value="${v}">${t}</option>`).join('');
  if (sel.dataset.html !== html) { sel.innerHTML = html; sel.dataset.html = html; if (keep !== undefined) sel.value = keep; }
}

function render() {
  const on = W.session === 'on';
  const rec = !!W.recording;
  const badge = $('wm-badge');
  badge.textContent = rec ? 'rec' : 'off';
  badge.className = 'badge' + (rec ? ' rec' : '');
  $('wm-record').classList.toggle('on', rec);
  $('wm-record').lastChild.textContent = rec ? 'Stop recording' : 'Record';
  $('wm-record').disabled = !on && !rec;
  $('wm-file').textContent = rec ? (W.file || '') : (W.last_file ? 'saved ' + W.last_file : '');
  const c = $('wm-count');
  if (rec && W.rows !== undefined) {
    const m = W.markers || {};
    const pol = (W.policy_rows / 50).toFixed(0), live = (W.live_rows / 50).toFixed(0);
    c.innerHTML = `<b>${W.seconds} s</b> recorded · policy ${pol} s (live ${live} s) · <b>${W.segments}</b> segments`
      + ` · flicks ${m.flick || 0}, moved ${m.handled_on || 0}, bad ${m.bad || 0}, stops ${(m.stop || 0) + (m.fall || 0)}`
      + (W.temps_max != null ? ` · motors ≤ ${W.temps_max} °C` : '')
      + (W.cost_ms ? ` · ${W.cost_ms.mean.toFixed(2)} ms a tick` : '');
  } else {
    c.textContent = W.error ? `stopped: ${W.error}` : 'every tick of the policy, in its own file';
  }
  document.querySelectorAll('.wm-mark').forEach((b) => (b.disabled = !rec));
  $('wm-card').querySelector('.wm-mark[data-kind="handled"]').classList.toggle('on', !!W.handled);
  // programs
  const sel = $('wm-program');
  const progs = W.programs || [];
  options(sel, progs.length ? progs.map((p) => [p.name, `${p.name} · ${p.title}`]) : [['', W.velocity ? '…' : 'needs a walking policy']], sel.value);
  sel.disabled = !progs.length || !!W.program;
  const go = $('wm-go');
  go.textContent = W.program ? 'Stop' : 'Start';
  go.classList.toggle('stop', !!W.program);
  go.disabled = !W.program && (!on || !progs.length);
  const p = W.program;
  $('wm-step').innerHTML = p
    ? `<b>${p.step}/${p.steps}</b> ${p.label}${p.waiting ? ' · <span class="warn">the stick has it</span>' : ''} · ${p.left_s} s left`
      + (W.live ? '' : ' · <span class="warn">shadow</span>')
    : (W.program_msg ? `last: ${W.program_msg}` : 'the stick or keys take over while held');
  $('wm-bar').style.width = p ? `${Math.round(100 * (1 - p.left_s / Math.max(1, p.total_s)))}%` : '0%';
  // noise
  const s = $('wm-sigma');
  const levels = (W.noise_levels || [0]).filter((x) => x === 0 || W.noise_allowed && (W.mode !== 'real' || x <= W.real_noise_max));
  options(s, levels.map((x) => [x, x === 0 ? 'off' : `σ ${x}`]), String(W.noise || 0));
  if (document.activeElement !== s) s.value = String(W.noise || 0);
  s.disabled = !W.noise_allowed;
  $('wm-noise-why').textContent = W.noise_allowed
    ? (W.noise ? `on the raw action, capped at 2σ (${(W.noise * 0.25 * 1e3).toFixed(0)} mrad at the joints)` : '')
    : 'off on the real hand (panel started without --allow-noise)';
}

async function poll() {
  if (busy) return;
  busy = true;
  const j = await wm('state');
  busy = false;
  if (j && j.ok) { W = j; render(); }
}

build();
poll();
setInterval(poll, 300);
