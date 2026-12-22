import { MODES, Viewer } from './viewer.js';
import { check, h, select, slider } from './controls.js';

const $ = (id) => document.getElementById(id);
const GB = 1024 ** 3;
const gb = (n) => (n / GB).toFixed(1);
const num = (n) => n.toLocaleString('en-US');
const SAVE = 'forge3d-settings';

async function api(path, body, method = 'POST') {
  const opts = { method };
  if (body instanceof FormData) opts.body = body;
  else if (body !== undefined) Object.assign(opts, { body: JSON.stringify(body), headers: { 'Content-Type': 'application/json' } });
  let res;
  try { res = await fetch(path, opts); } catch { throw new Error('The server does not respond. Check that the run.bat window is open.'); }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(typeof data.detail === 'string' ? data.detail : `Server error ${res.status}`);
  return data;
}

// ---------------------------------------------------------------- state
const prep = { background: 'auto', threshold: 10, shadow_lift: 0.3, gamma: 1 };
const params = {
  variant: 'turbo', seed: 42, steps: 8, guidance: 5, octree: 320, resolution: 1024, texture: true, delight: true,
  target_faces: 40000, texture_size: 1024, upscale: true, taubin: 0, flatten: 0, smooth_angle: 45, topology: 'triangles', normal_map: true,
};
let engine = 'hunyuan3d';
let server = null;         // /api/state
let image = null;          // {id, url, width, height}
let usedMode = null;
const MV = 'hunyuan3d_mv';  // the only model for sheets with several views, and only for them
const multi = () => engine === MV;
let single = 'hunyuan3d';  // the model to return to for an ordinary picture
let job = null;            // {id, started, uploading}
let current = null;        // shown result
let gallery = [];
const origin = new Map();  // result id -> upload id, for repaint with fresh shadow settings

try {
  const s = JSON.parse(localStorage.getItem(SAVE) ?? '{}');
  for (const [to, from] of [[prep, s.prep], [params, s.params]]) {
    for (const k in to) if (typeof from?.[k] === typeof to[k]) to[k] = from[k];
  }
  if (typeof s.engine === 'string') engine = s.engine;
} catch { /* first run */ }
const save = () => localStorage.setItem(SAVE, JSON.stringify({ prep, params, engine }));

// --------------------------------------------------------------- viewer
let viewer = null;
try {
  viewer = new Viewer($('canvas'));
} catch (e) {
  $('empty').replaceChildren(h('b', {}, 'Viewer unavailable'), h('span', {}, 'The browser did not provide WebGL 2. You can still download the files.'));
}

function setMode(mode) {
  viewer?.setMode(mode);
  for (const b of $('modes').children) b.setAttribute('aria-pressed', b.value === mode);
}
$('modes').append(...MODES.map(([id, title], i) =>
  h('button', { type: 'button', value: id, title: `Key ${i + 1}`, onclick: () => setMode(id) }, title)));
setMode('shaded');

const light = () => viewer?.setLight(+$('light-angle').value, +$('light-power').value);
$('light-angle').oninput = $('light-power').oninput = light;
const toggle = (id, fn) => $(id).addEventListener('click', (e) => {
  const on = e.currentTarget.getAttribute('aria-pressed') !== 'true';
  e.currentTarget.setAttribute('aria-pressed', on);
  fn(on);
});
toggle('toggle-grid', (on) => viewer?.setGrid(on));
toggle('toggle-spin', (on) => viewer?.setSpin(on));
$('fit').onclick = () => viewer?.fit();
addEventListener('keydown', (e) => {
  if (e.ctrlKey && e.key === 'Enter') { e.preventDefault(); $('panel').requestSubmit(); return; }
  if (e.ctrlKey || e.altKey || e.metaKey || /INPUT|SELECT|TEXTAREA/.test(e.target.tagName) || document.querySelector('dialog[open]')) return;
  if (e.code === 'KeyF') viewer?.fit();
  else if (MODES[+e.key - 1]) setMode(MODES[+e.key - 1][0]);
});

// ---------------------------------------------------------------- image
let prepTimer = 0, prepTicket = 0;
const imageError = (text) => { $('image-error').textContent = text ?? ''; $('image-error').hidden = !text; };

function schedulePrepare(delay = 220) {
  if (!image || multi()) return;
  clearTimeout(prepTimer);
  prepTimer = setTimeout(async () => {
    const ticket = ++prepTicket;
    $('preview-busy').hidden = false;
    try {
      const r = await api('/api/prepare', { image: image.id, ...prep });
      if (ticket !== prepTicket) return;
      imageError();
      usedMode = r.used;
      image.prepared = r.url;
    } catch (e) {
      if (ticket !== prepTicket) return;
      image.prepared = null;
      imageError(e.message);
    }
    $('preview-busy').hidden = true;
    showPreview();
    syncFields();
  }, delay);
}

function showPreview() {
  const raw = multi() || $('compare').getAttribute('aria-pressed') === 'true' || !image?.prepared;
  $('drop').classList.toggle('has', !!image);
  $('preview').hidden = !image;
  $('preview-bar').hidden = !image;
  if (!image) return;
  $('compare').hidden = multi();
  $('preview').src = raw ? image.url : image.prepared;
  const how = { alpha: 'own transparency', black: 'black background', birefnet: 'BiRefNet', isnet: 'ISNet', none: 'background kept' }[usedMode];
  $('preview-info').textContent = `${image.width} × ${image.height}${multi() && image.views.length ? `, ${image.views.length} views` : how ? `, ${how}` : ''}`;
}

// ---------------------------------------------- sheets with several views
const VIEW_NAMES = [['front', 'Front'], ['left', 'Left side'], ['back', 'Back'], ['right', 'Right side'], ['top', 'Top'], ['bottom', 'Bottom'], ['skip', 'Not used']];
function viewsProblem() {           // same rules as views.problem on the server
  if (!image) return '';
  if (!image.views.length) return 'Hunyuan3D-2mv needs a sheet with several views on a plain background. Choose another model for this picture';
  const used = image.views.map((v) => v.name).filter((n) => n !== 'skip');
  if (new Set(used).size < used.length) return 'Two views have the same name';
  if (!used.includes('front')) return 'Choose the front view';
  if (!['left', 'back', 'right'].some((n) => used.includes(n))) return 'The shape needs at least one more view: left, back or right';
  return '';
}
function renderViews() {
  const count = image?.views.length ?? 0;
  $('views').hidden = !image || !(count || multi());
  $('view-list').hidden = !multi();
  $('views-hint').hidden = !count;
  $('views-hint').textContent = multi() ? 'Check the names of the views' : `${count} views found. To use them, choose Hunyuan3D-2mv. This model takes the whole picture as one object`;
  $('view-list').replaceChildren(...(image?.views ?? []).map((v, i) => {
    const box = h('select', { ariaLabel: `Name of view ${i + 1}`, onchange: () => { v.name = box.value; syncFields(); } },
      ...VIEW_NAMES.map(([value, title]) => h('option', { value }, title)));
    box.value = v.name;
    return h('div', { className: 'tile', title: 'On the left side view the front of the object points to the left' }, h('img', { src: v.url, alt: '' }), box);
  }));
}
function setEngine(key) {
  if (key !== engine) {
    const active = activePreset() ?? 'balanced';
    engine = key;
    applyPreset(active);
  }
  if (!multi()) single = engine;
  if (multi()) {
    clearTimeout(prepTimer);
    prepTicket++;                   // forget a cutout that is still running
    $('preview-busy').hidden = true;
    imageError();
  } else if (!image?.prepared) schedulePrepare(0);
  renderViews();
  showPreview();
  syncFields();
}

async function setFile(file) {
  if (!file) return;
  imageError();
  const body = new FormData();
  body.append('file', file);
  $('preview-busy').hidden = false;
  try {
    image = await api('/api/upload', body);
    usedMode = null;
    $('compare').setAttribute('aria-pressed', 'false');
    // two objects are more often just two objects, so a pair does not switch the model
    setEngine(image.views.length > 2 || (multi() && image.views.length) ? MV : single);
  } catch (e) {
    $('preview-busy').hidden = true;
    imageError(e.message);
  }
  syncFields();
}
$('file').onchange = (e) => { setFile(e.target.files[0]); e.target.value = ''; };
$('drop').onkeydown = (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); $('file').click(); } };
toggle('compare', showPreview);
// A picture dropped anywhere is accepted; otherwise the browser would leave the page.
addEventListener('dragover', (e) => { e.preventDefault(); $('drop').classList.add('over'); });
addEventListener('dragleave', (e) => { if (!e.relatedTarget) $('drop').classList.remove('over'); });
addEventListener('drop', (e) => { e.preventDefault(); $('drop').classList.remove('over'); setFile(e.dataTransfer.files[0]); });
addEventListener('paste', (e) => {
  const f = [...(e.clipboardData?.files ?? [])].find((x) => x.type.startsWith('image/'));
  if (f) setFile(f);
});

// --------------------------------------------------------------- fields
const onPrep = () => { save(); syncFields(); schedulePrepare(); };
const onParam = (key) => {
  if (key === 'variant') params.steps = params.variant === 'full' ? 40 : 8;
  save();
  syncFields();
};
const dice = h('button', { type: 'button', title: 'Random seed', onclick: () => { params.seed = Math.floor(Math.random() * 2 ** 31); onParam('seed'); } }, 'Random');

const F = {
  background: select(prep, 'background', 'Background', [['auto', 'Automatic'], ['black', 'Object on black'], ['alpha', 'Already transparent'],
    ['birefnet', 'Remove: BiRefNet'], ['isnet', 'Remove: ISNet'], ['none', 'Keep']], onPrep,
  'Background removal networks run on the CPU and take no VRAM'),
  threshold: slider(prep, 'threshold', 'Black threshold', { min: 0, max: 80, hint: 'What counts as background. Lower it if dark edges of the object disappear' }, onPrep),
  shadow_lift: slider(prep, 'shadow_lift', 'Shadow Lift', { min: 0, max: 1, step: 0.01, hint: 'Brightens deep shadows so that the model does not read them as holes' }, onPrep),
  gamma: slider(prep, 'gamma', 'Gamma', { min: 0.4, max: 3, step: 0.01, hint: 'Above 1: brighter midtones' }, onPrep),
  variant: select(params, 'variant', 'Variant', [['turbo', 'Turbo'], ['full', 'Full']], onParam, 'Full is slower and follows the image more closely'),
  steps: slider(params, 'steps', 'Steps', { min: 1, max: 100 }, onParam),
  guidance: slider(params, 'guidance', 'Guidance Scale', { min: 0, max: 20, step: 0.1, hint: 'How strictly to follow the image' }, onParam),
  octree: slider(params, 'octree', 'Octree Resolution', { min: 128, max: 512, step: 32, hint: 'Density of the volume grid. Higher: finer detail, slower' }, onParam),
  resolution: select(params, 'resolution', 'Resolution', [[512, '512³'], [1024, '1024³'], [1536, '1536³']], onParam, 'Density of the voxel grid. Higher: finer detail, much slower'),
  seed: slider(params, 'seed', 'Seed', { min: 0, max: 2147483647, button: dice }, onParam),
  target_faces: slider(params, 'target_faces', 'Target Polycount', { min: 1000, max: 200000, step: 1000, hint: 'Triangle limit after decimation' }, onParam),
  topology: select(params, 'topology', 'Topology', [['triangles', 'Triangles'], ['quads', 'Quads']], onParam, 'Quads are easier to edit and animate. They need more faces for the same detail: about 100,000 for hard surfaces. Only the .obj file keeps them'),
  texture: check(params, 'texture', 'Texture', onParam),
  normal_map: check(params, 'normal_map', 'Normal map', onParam, 'Brings back the small detail that was lost with the polygons'),
  texture_size: select(params, 'texture_size', 'Texture Size', [[1024, '1024 × 1024'], [2048, '2048 × 2048'], [4096, '4096 × 4096']], onParam),
  upscale: check(params, 'upscale', 'Sharpen texture (Real-ESRGAN)', onParam, 'Enlarges the painted views or your own views with a neural network. Without it 2048 and 4096 textures look blurry'),
  delight: check(params, 'delight', 'Remove light and shadows (Delight)', onParam, 'Keeps highlights and shadows of the picture out of the texture. Turn it off if colors shift'),
  smooth_angle: slider(params, 'smooth_angle', 'Smooth angle, °', { min: 0, max: 180, hint: 'Edges sharper than this angle stay hard' }, onParam),
  flatten: slider(params, 'flatten', 'Smooth out dents', { min: 0, max: 100, hint: 'Evens out waves on large surfaces and keeps the edges. High values also remove shallow relief, such as window frames' }, onParam),
  taubin: slider(params, 'taubin', 'Shape smoothing', { min: 0, max: 50, hint: 'Taubin passes. Removes ripples, but small detail too' }, onParam),
};
$('image-fields').append(...['background', 'threshold', 'shadow_lift', 'gamma'].map((k) => F[k].el));
$('gen-fields').append(...['variant', 'steps', 'guidance', 'octree', 'resolution', 'seed'].map((k) => F[k].el));
$('mesh-fields').append(...['target_faces', 'topology', 'smooth_angle', 'flatten', 'taubin', 'texture', 'texture_size', 'normal_map', 'upscale', 'delight'].map((k) => F[k].el));

const presetValues = (key) => ({ ...server.presets[key].common, ...server.presets[key][engine] });
function applyPreset(key) {
  Object.assign(params, presetValues(key));
  save();
  syncFields();
}
function missing() {
  const r = server.requirements[engine];
  const extra = params.texture ? [...(params.delight ? r.delight : []), ...(params.upscale ? r.upscale : [])] : [];
  const keys = [...(engine === 'hunyuan3d' && params.variant === 'full' ? r.full : r.shape), ...(params.resolution > 512 ? r.detail : []), ...(params.texture ? r.paint : []), ...extra];
  return keys.filter((k) => !server.components[k].ready);
}

function syncFields() {
  if (!server) return;
  const hy = engine === 'hunyuan3d' || multi();
  F.steps.limits(1, hy && (params.variant === 'turbo' || multi()) ? 20 : hy ? 100 : 50);
  if (!hy) params.texture_size = Math.min(params.texture_size, 2048);     // their color comes from the mesh, 4K adds nothing
  F.texture_size.el.querySelector('option[value="4096"]').disabled = !hy;
  for (const f of Object.values(F)) f.sync();
  F.threshold.el.hidden = !(prep.background === 'black' || (prep.background === 'auto' && (!image || usedMode === 'black')));
  for (const k of ['background', 'shadow_lift', 'gamma']) F[k].el.hidden = multi();
  if (multi()) F.threshold.el.hidden = true;
  F.octree.el.hidden = !hy;
  F.variant.el.hidden = !hy || multi();
  F.resolution.el.hidden = engine !== 'trellis2';
  F.steps.el.hidden = engine === 'spar3d';
  F.texture_size.el.hidden = F.normal_map.el.hidden = !params.texture;
  F.upscale.el.hidden = F.delight.el.hidden = !hy || !params.texture;
  for (const b of $('presets').children) {
    const v = presetValues(b.value);
    b.setAttribute('aria-pressed', Object.keys(v).every((k) => params[k] === v[k]));
  }
  for (const r of $('engines').querySelectorAll('input')) r.checked = r.value === engine;

  const need = missing();
  const size = need.reduce((s, k) => s + server.components[k].gb, 0);
  $('need').hidden = !need.length;
  $('need').textContent = `Weights to download first: ${size < 0.1 ? `${Math.round(size * 1024)} MB` : `${size.toFixed(1)} GB`}`;
  const wrong = multi() ? viewsProblem() : '';
  $('views-note').textContent = wrong;
  $('views-note').hidden = !wrong;
  $('go').disabled = !!job || !!wrong || !(multi() ? image : image?.prepared);
  $('go').textContent = job ? 'Working' : 'Create model';
  $('repaint').disabled = $('rebuild').disabled = $('profile').disabled = $('gpu-select').disabled = !!job;
}

// Hardware: the presets follow the GPU memory profile.
const activePreset = () => [...$('presets').children].find((b) => b.getAttribute('aria-pressed') === 'true')?.value;
function renderHardware() {
  const hw = server.hardware;
  $('gpu-select').hidden = hw.gpus.length < 2;
  $('gpu-select').replaceChildren(...hw.gpus.map((g) => h('option', { value: g.id }, `${g.id}: ${g.name}`)));
  $('gpu-select').value = hw.gpu;
  const title = (id) => hw.profiles.find((p) => p.id === id).title;
  $('profile').replaceChildren(h('option', { value: 0 }, `Auto (${title(hw.auto)})`), ...hw.profiles.map((p) => h('option', { value: p.id }, p.title)));
  $('profile').value = hw.choice;
  $('keep').checked = hw.keep_loaded;
  $('profile-note').textContent = hw.profiles.find((p) => p.id === hw.profile).note;
}
$('profile').onchange = $('gpu-select').onchange = async () => {
  const preset = activePreset();
  try {
    Object.assign(server, await api('/api/hardware', { gpu: +$('gpu-select').value, profile: +$('profile').value }));
    if (preset) applyPreset(preset); else syncFields();
  } catch (e) { addLog({ level: 'error', text: e.message }); }
  renderHardware();
};

$('keep').onchange = async (e) => {
  try { Object.assign(server, await api('/api/memory', { keep_loaded: e.target.checked })); }
  catch (err) { addLog({ level: 'error', text: err.message }); }
  renderHardware();
};

function buildEngines() {
  $('engines').replaceChildren(...Object.entries(server.engines).map(([key, e]) => {
    const radio = h('input', { type: 'radio', name: 'engine', value: key, onchange: () => setEngine(key) });
    return h('label', { className: 'engine', title: `License: ${e.license}` }, radio, h('b', {}, e.title),
      h('span', { className: 'state', id: `state-${key}` }), h('p', {}, e.tagline));
  }));
  $('presets').replaceChildren(...Object.entries(server.presets).map(([key, p]) =>
    h('button', { type: 'button', value: key, onclick: () => applyPreset(key) }, p.title)));
}

// --------------------------------------------------------------- weights
function renderModels() {
  for (const [key, r] of Object.entries(server.requirements)) {
    const need = [...r.shape, ...r.detail, ...r.paint, ...r.delight];
    const ready = need.filter((k) => server.components[k].ready).length;
    $(`state-${key}`).textContent = ready === need.length ? 'on disk' : ready ? 'partly on disk' : 'not downloaded';
  }
  const list = $('model-list');
  const entries = Object.entries(server.components);
  const focused = document.activeElement?.dataset?.model;
  list.replaceChildren(...entries.map(([key, c]) => {
    const active = c.status === 'active';
    const action = c.ready ? h('span', { className: 'done' }, 'On disk')
      : h('button', { type: 'button', className: 'btn small', 'data-model': key, onclick: () => modelAction(key, active) },
          active ? 'Stop' : c.status === 'error' ? 'Resume' : 'Download');
    const li = h('li', {}, h('span', {}, c.title, ' ', h('span', { className: 'dim num' }, `${c.gb} GB`)), action);
    if (active) {
      const bar = h('i');
      bar.style.width = `${c.total ? (c.done / c.total) * 100 : 0}%`;
      li.append(h('div', { className: 'track' }, bar), h('p', { className: 'dim num' }, transfer(c)));
    }
    if (c.status === 'error' && !c.ready) li.append(h('p', { className: 'error' }, c.message));
    if (c.gated && !c.ready) li.append(h('p', { className: 'dim' }, 'Access on request: ', h('a', { href: `https://huggingface.co/${c.repo}`, target: '_blank', rel: 'noreferrer' }, 'model page')));
    return li;
  }));
  if (focused) list.querySelector(`[data-model="${focused}"]`)?.focus();
}
const transfer = (c) => c.total ? `${gb(c.done)} of ${gb(c.total)} GB, ${(c.speed / 1024 ** 2).toFixed(0)} MB/s` : 'Connecting';
async function modelAction(key, active) {
  try { await api(`/api/models/${key}/${active ? 'cancel' : 'download'}`); } catch (e) { addLog({ level: 'error', text: e.message }); }
}
$('open-models').onclick = () => $('models').showModal();
$('close-models').onclick = () => $('models').close();
$('token-form').onsubmit = async (e) => {
  e.preventDefault();
  try {
    const r = await api('/api/token', { token: $('token').value });
    $('token').value = '';
    $('token-note').textContent = r.token ? 'Token accepted until the app closes.' : 'Token removed.';
  } catch (err) { $('token-note').textContent = err.message; }
};

// ----------------------------------------------------------------- jobs
function progress(title, note = '', index = 0, count = 1, fraction = 0) {
  $('job-title').textContent = title;
  $('job-note').textContent = note;
  const bar = $('bar');
  if (bar.children.length !== count) bar.replaceChildren(...Array.from({ length: count }, () => h('div', {}, h('i'))));
  [...bar.children].forEach((d, i) => d.firstChild.style.setProperty('--f', i < index ? 1 : i === index ? fraction : 0));
  bar.setAttribute('aria-valuenow', Math.round(((index + fraction) / count) * 100));
}
const showProgress = (m) => progress(m.stage, [`stage ${m.index + 1} of ${m.count}`, m.note].filter(Boolean).join(', '), m.index, m.count, m.fraction);

function setJob(j) {
  job = j;
  $('cancel').hidden = !j;
  $('cancel').disabled = false;
  if (!j) $('draft').hidden = true;
  syncFields();
}
setInterval(() => {
  if (!job) return;
  const s = Math.floor((Date.now() - job.started) / 1000);
  $('job-time').textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}, 250);

async function start(path, body, upload) {
  setJob({ started: Date.now() });
  progress('Starting');
  try {
    const r = await api(path, body);
    if (upload) origin.set(r.id, upload);
  } catch (e) {
    setJob(null);
    progress('Could not start', e.message);
    addLog({ level: 'error', text: e.message });
  }
}
$('panel').onsubmit = (e) => {
  e.preventDefault();
  if ($('go').disabled) return;
  const views = multi() ? image.views.map((v) => v.name) : null;
  start('/api/generate', { engine, prepare: { image: image.id, ...prep }, params, views }, views ? null : image.id);
};
$('repaint').onclick = () => {
  const same = image?.prepared && origin.get(current.id) === image.id;
  start('/api/repaint', { source: current.id, prepare: same ? { image: image.id, ...prep } : null, params: { ...params, texture: true } }, same ? image.id : null);
};
$('rebuild').onclick = () => start('/api/rebuild', { source: current.id, params }, origin.get(current.id));
$('cancel').onclick = async () => {
  $('cancel').disabled = true;
  $('job-note').textContent = 'stopping';
  try { await api('/api/cancel'); } catch (e) { addLog({ level: 'error', text: e.message }); $('cancel').disabled = false; }
};

function onJob(m) {
  if (m.state === 'started') {
    setJob({ id: m.job.id, started: job?.started ?? Date.now() });
    progress('Preparing the model');
    return;
  }
  setJob(null);
  if (m.state === 'done') {
    progress('Done', '', 0, 1, 1);
    gallery = [m.result, ...gallery.filter((g) => g.id !== m.result.id)];
    show(m.result);
  } else {
    progress(m.state === 'cancelled' ? 'Stopped' : 'Error', m.message ?? '');
    if (current) show(current);      // replace the untextured preview, if any
    else viewer?.clear(), $('empty').hidden = false;
  }
}

async function loadModel(url) {
  try {
    await viewer?.load(url);
    if (viewer) $('empty').hidden = true;
  } catch { addLog({ level: 'error', text: 'Could not open the model in the viewer' }); }
}
function show(r) {
  current = r;
  $('draft').hidden = true;
  loadModel(r.urls.glb);
  const facts = [['Model', server.engines[r.engine].title], r.quads ? ['Quads', num(r.quads)] : ['Faces', num(r.faces)], ['Vertices', num(r.vertices)],
    ['Texture', r.textured ? r.params.texture_size : 'none'], ...(r.views ? [['Views', r.views]] : []), ['Seed', r.params.seed], ['Time', `${Math.round(r.seconds)} s`]];
  $('facts').replaceChildren(...facts.map(([k, v]) => h('div', {}, h('dt', {}, k), h('dd', {}, String(v)))));
  $('repaint').textContent = r.textured ? 'Repaint' : 'Add texture';
  $('dl-glb').href = `/api/download/${r.id}/glb`;
  $('dl-obj').href = `/api/download/${r.id}/obj`;
  $('result').hidden = false;
  renderHistory();
}
function renderHistory() {
  $('history').replaceChildren(...gallery.map((g) => h('button', {
    type: 'button', className: 'thumb', 'aria-current': g.id === current?.id, title: `${when(g)}. Delete key removes it`, onclick: () => show(g),
    onkeydown: (e) => { if (e.key === 'Delete') askDelete([g.id]); },
  }, h('img', { src: g.thumb, alt: '', loading: 'lazy' }), h('span', {}, server.engines[g.engine].title)))
    .map((b, i) => h('div', { className: 'item' }, b, h('button', {
      type: 'button', className: 'remove', title: 'Delete', 'aria-label': `Delete the model from ${when(gallery[i])}`, onclick: () => askDelete([gallery[i].id]),
    }, '×'))));
  $('open-manage').disabled = !gallery.length;
  if ($('manage').open) renderManage();
}

// ------------------------------------------------------ history manager
const when = (g) => new Date(g.created * 1000).toLocaleString('en-US', { dateStyle: 'medium', timeStyle: 'short' });
const size = (list) => {
  const mb = list.reduce((s, g) => s + g.bytes, 0) / 1024 ** 2;
  return mb < 1024 ? `${mb.toFixed(0)} MB` : `${(mb / 1024).toFixed(1)} GB`;
};
const models = (n) => `${n} model${n === 1 ? '' : 's'}`;
const picked = new Set();

function syncManage() {
  const chosen = gallery.filter((g) => picked.has(g.id));
  $('manage-info').textContent = chosen.length ? `${chosen.length} of ${gallery.length} selected, ${size(chosen)}` : `${models(gallery.length)}, ${size(gallery)}`;
  $('delete-selected').disabled = !chosen.length;
  $('select-all').textContent = chosen.length && chosen.length === gallery.length ? 'Clear selection' : 'Select all';
}
function renderManage() {
  for (const id of picked) if (!gallery.some((g) => g.id === id)) picked.delete(id);
  $('manage-grid').replaceChildren(...gallery.map((g) => h('label', { className: 'card' },
    h('input', { type: 'checkbox', checked: picked.has(g.id), onchange: (e) => { picked[e.target.checked ? 'add' : 'delete'](g.id); syncManage(); } }),
    h('img', { src: g.thumb, alt: '', loading: 'lazy' }), h('b', {}, server.engines[g.engine].title),
    h('span', { className: 'dim num' }, when(g)), h('span', { className: 'dim num' }, `${num(g.faces)} faces, ${size([g])}`))));
  syncManage();
}
$('open-manage').onclick = () => { picked.clear(); renderManage(); $('manage').showModal(); };
$('close-manage').onclick = () => $('manage').close();
$('select-all').onclick = () => {
  if (gallery.every((g) => picked.has(g.id))) picked.clear(); else gallery.forEach((g) => picked.add(g.id));
  renderManage();
};
$('open-folder').onclick = () => api('/api/open-outputs').catch((e) => addLog({ level: 'error', text: e.message }));
$('delete-selected').onclick = () => askDelete([...picked]);

let doomed = [];
function askDelete(ids) {
  doomed = ids;
  $('confirm-title').textContent = `Delete ${models(ids.length)}?`;
  $('confirm-text').textContent = `This frees ${size(gallery.filter((g) => ids.includes(g.id)))} on disk. The files cannot be restored.`;
  $('confirm-error').hidden = true;
  $('confirm-yes').disabled = false;
  $('confirm').showModal();
}
$('confirm-no').onclick = () => $('confirm').close();
$('confirm-yes').onclick = async () => {
  $('confirm-yes').disabled = true;
  try {
    const r = await api('/api/gallery/delete', { ids: doomed });
    onRemoved(r.deleted);
    if (!r.failed.length) { $('confirm').close(); return; }
    doomed = r.failed;
    $('confirm-error').textContent = `Could not delete ${models(r.failed.length)}: the files are in use. Try again in a moment.`;
  } catch (e) { $('confirm-error').textContent = e.message; }
  $('confirm-error').hidden = false;
  $('confirm-yes').disabled = false;
};
// Runs for the reply and for the broadcast, so other open tabs stay in step.
function onRemoved(ids) {
  gallery = gallery.filter((g) => !ids.includes(g.id));
  if (current && ids.includes(current.id)) {
    current = null;
    if (gallery.length && !job) { show(gallery[0]); return; }
    $('result').hidden = true;
    if (!job) { viewer?.clear(); $('empty').hidden = false; }
  }
  renderHistory();
}

// ------------------------------------------------------------ log, stats
function addLog({ time, level, text }) {
  const log = $('log');
  const stick = log.scrollHeight - log.scrollTop - log.clientHeight < 30;
  log.append(h('div', { className: level }, h('time', {}, time ?? new Date().toLocaleTimeString('en-GB')), h('span', {}, text)));
  while (log.children.length > 400) log.firstChild.remove();
  if (stick) log.scrollTop = log.scrollHeight;
}

const trail = [];
function onStats(s) {
  const meter = (id, part, text) => {
    $(`${id}-num`).textContent = text;
    $(`${id}-bar`).style.width = `${part * 100}%`;
    $(`${id}-bar`).classList.toggle('hot', part > 0.93 && id !== 'gpu');
  };
  $('gpu').textContent = server?.hardware.gpus.length > 1 ? '' : s.gpu ?? 'No NVIDIA graphics card found';
  meter('vram', s.vram_total ? s.vram_used / s.vram_total : 0, `${gb(s.vram_used)} / ${gb(s.vram_total)} GB`);
  meter('ram', s.ram_used / s.ram_total, `${gb(s.ram_used)} / ${gb(s.ram_total)} GB`);
  meter('gpu', s.gpu_load / 100, `${s.gpu_load} %, ${s.gpu_temp} °C`);
  trail.push(s.vram_total ? s.vram_used / s.vram_total : 0);
  if (trail.length > 180) trail.shift();
  const c = $('spark'), w = c.clientWidth, ht = c.clientHeight, dpr = devicePixelRatio;
  if (!w || !ht) return;
  c.width = w * dpr; c.height = ht * dpr;
  const g = c.getContext('2d');
  g.scale(dpr, dpr);
  g.beginPath();
  trail.forEach((v, i) => g.lineTo(w - (trail.length - 1 - i) * (w / 179), ht - 1 - v * (ht - 2)));
  g.strokeStyle = '#ee8a33';
  g.stroke();
  g.lineTo(w, ht); g.lineTo(w - (trail.length - 1) * (w / 179), ht);
  g.fillStyle = '#ee8a3326';
  g.fill();
}

function onDownload(m) {
  if (m.key.startsWith('rembg')) {
    $('preview-busy').textContent = m.status === 'active' && m.total ? `Downloading the background network, ${Math.round((m.done / m.total) * 100)} %` : 'Processing';
    return;
  }
  const { type, key, ...rest } = m;
  const { title, repo, gb: size, gated, ready } = server.components[key];
  server.components[key] = { title, repo, gb: size, gated, ready, ...rest };
  renderModels();
  if (job && m.status === 'active') progress(`Downloading: ${m.title}`, transfer(m), 0, 1, m.total ? m.done / m.total : 0);
  if (job && m.status === 'done') progress('Preparing the model');
  if (m.status !== 'active') syncFields();
}

// ------------------------------------------------------------ connection
async function connect() {
  const ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onmessage = (e) => {
    const m = JSON.parse(e.data);
    if (m.type === 'stats') onStats(m);
    else if (!server) return;
    else if (m.type === 'log') addLog(m);
    else if (m.type === 'progress') showProgress(m);
    else if (m.type === 'download') onDownload(m);
    else if (m.type === 'job') onJob(m);
    else if (m.type === 'removed') onRemoved(m.ids);
    else if (m.type === 'preview') loadModel(m.url).then(() => { $('draft').hidden = !job; $('result').hidden = !!job; });
  };
  ws.onopen = async () => { $('link').hidden = true; await refresh(); };
  ws.onclose = () => { $('link').hidden = false; setTimeout(connect, 1500); };
}

// Full resync, also after a reconnect: a job may have started or ended meanwhile.
async function refresh() {
  const first = !server;
  server = await api('/api/state', undefined, 'GET');
  if (!server.engines[engine]) engine = 'hunyuan3d';
  if (!multi()) single = engine;
  if (first) buildEngines();
  renderHardware();
  if (image && !image.prepared) schedulePrepare(0);    // the server was restarted after an error
  onStats(server.stats);
  $('log').replaceChildren();
  server.log.forEach(addLog);
  renderModels();
  gallery = await api('/api/gallery', undefined, 'GET');
  if (server.job) {
    setJob({ id: server.job.id, started: job?.started ?? Date.now() });
    if (server.job.progress) showProgress(server.job.progress);
  } else {
    if (job) progress('Ready');
    setJob(null);
  }
  if (!current && gallery.length) show(gallery[0]);
  else renderHistory();
}

progress('Ready');
connect();
