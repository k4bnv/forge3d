// Form fields bound to one plain object. Each builder returns {el, sync}.
export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k in el && k !== 'list') el[k] = v;
    else el.setAttribute(k, v);
  }
  el.append(...children.filter((c) => c != null));
  return el;
}

export function slider(store, key, label, { min, max, step = 1, hint = '', button = null }, changed) {
  const name = h('span', {}, label);
  const range = h('input', { type: 'range', min, max, step, tabIndex: -1, ariaLabel: label });
  const num = h('input', { type: 'number', min, max, step, ariaLabel: label });
  const el = h('div', { className: 'field', title: hint }, range, name, num, button);
  const digits = (String(step).split('.')[1] ?? '').length;
  const sync = () => {
    const v = store[key];
    range.value = v;
    if (document.activeElement !== num) num.value = Number(v).toFixed(digits);
    range.style.setProperty('--p', `${((range.value - range.min) / (range.max - range.min)) * 100}%`);
  };
  const set = (raw) => {
    const lo = +range.min, hi = +range.max;
    const v = Math.min(hi, Math.max(lo, Math.round(raw / step) * step));
    store[key] = +v.toFixed(digits);
    sync();
    changed(key);
  };
  range.addEventListener('input', () => set(+range.value));
  num.addEventListener('change', () => { if (num.value !== '') set(+num.value); num.value = Number(store[key]).toFixed(digits); });
  num.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); num.blur(); } });
  const limits = (lo, hi) => { for (const i of [range, num]) { i.min = lo; i.max = hi; } };
  return { el, sync, limits };
}

export function select(store, key, label, options, changed, hint = '') {
  const box = h('select', { ariaLabel: label }, ...options.map(([v, t]) => h('option', { value: v }, t)));
  const numeric = typeof options[0][0] === 'number';
  box.addEventListener('change', () => { store[key] = numeric ? +box.value : box.value; changed(key); });
  return { el: h('div', { className: 'field', title: hint }, h('span', {}, label), box), sync: () => { box.value = store[key]; } };
}

export function check(store, key, label, changed, hint = '') {
  const box = h('input', { type: 'checkbox' });
  box.addEventListener('change', () => { store[key] = box.checked; changed(key); });
  return { el: h('label', { className: 'check', title: hint }, box, label), sync: () => { box.checked = store[key]; } };
}
