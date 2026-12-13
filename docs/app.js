'use strict';
const NS = 'http://www.w3.org/2000/svg';
function h(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === '') continue;
    if (k === 'text') e.textContent = v; else if (k.startsWith('on')) e.addEventListener(k.slice(2), v); else e.setAttribute(k, v);
  }
  e.append(...kids.flat().filter(k => k != null && k !== ''));
  return e;
}
function s(tag, attrs, parent, text) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text != null) e.textContent = text;
  parent.append(e);
  return e;
}
const nf = new Intl.NumberFormat('en-GB');

function lossChart(box, curve) {
  const W = box.clientWidth, H = 260, m = { l: 44, r: 14, t: 12, b: 28 };
  box.replaceChildren();
  const root = s('svg', { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: 'img', 'aria-label': 'Training and validation loss' }, box);
  const top = Math.ceil(Math.max(...curve.map(c => c.val))), last = curve.at(-1).step;
  const x = v => m.l + (W - m.l - m.r) * v / last, y = v => m.t + (H - m.t - m.b) * (1 - v / top);
  for (let t = 0; t <= top; t += top > 4 ? 2 : 1) {
    s('line', { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t), class: t ? 'grid-line' : 'axis-line' }, root);
    s('text', { x: m.l - 8, y: y(t) + 4, class: 'tick', 'text-anchor': 'end' }, root, t);
  }
  for (let t = 0; t <= last; t += 1000) s('text', { x: x(t), y: H - 8, class: 'tick', 'text-anchor': 'middle' }, root, nf.format(t));
  for (const [key, color] of [['train', 'var(--series-1)'], ['val', 'var(--series-2)']]) {
    s('path', { d: curve.map((c, i) => `${i ? 'L' : 'M'}${x(c.step).toFixed(1)},${y(c[key]).toFixed(1)}`).join(''), class: 'line', style: `stroke:${color}` }, root);
  }
}


// Live generation: fetch the exported weights once, then sample token by token in the page.
function generatorCard(tok) {
  const prompt = h('textarea', { id: 'prompt', 'aria-label': 'Prompt' }); prompt.value = 'ROMEO:';
  const out = h('pre', { class: 'gen-out', 'aria-live': 'polite', id: 'gen-out' });
  const status = h('p', { class: 'sub', id: 'gen-status', text: 'Weights load when you first press Generate (about 3.7 MB).' });
  const slider = (id, label, min, max, stepv, value, fmt) => {
    const input = h('input', { type: 'range', id, min, max, step: stepv, value });
    const val = h('output', { for: id, text: fmt(+value) });
    input.addEventListener('input', () => { val.textContent = fmt(+input.value); });
    return [h('label', { class: 'knob', for: id }, h('span', { text: label }), val, input), input];
  };
  const [tK, temp] = slider('temp', 'Temperature', 0, 1.5, 0.05, 0.8, v => v === 0 ? '0 (greedy)' : v.toFixed(2));
  const [kK, topk] = slider('topk', 'Top-k', 0, 200, 5, 0, v => v === 0 ? 'off' : String(v));
  const [pK, topp] = slider('topp', 'Top-p', 0.1, 1, 0.05, 0.9, v => v >= 1 ? 'off' : v.toFixed(2));
  const [nK, len] = slider('len', 'New tokens', 20, 300, 10, 120, v => String(v));
  const seed = h('input', { type: 'number', id: 'seed', min: 0, value: 0, inputmode: 'numeric' });
  const seedK = h('label', { class: 'knob', for: 'seed' }, h('span', { text: 'Seed' }), seed);
  const go = h('button', { class: 'primary', type: 'button', id: 'generate', text: 'Generate' });
  const stop = h('button', { class: 'ghost', type: 'button', id: 'stop', text: 'Stop', disabled: 'disabled' });
  let model = null, running = false;
  async function load() {
    if (model) return model;
    status.textContent = 'Loading weights…';
    const [m, bin] = await Promise.all([fetch('model/model.json'), fetch('model/model.bin')]);
    if (!m.ok || !bin.ok) throw new Error(`could not load the weights (HTTP ${m.ok ? bin.status : m.status})`);
    model = MiniGPT.loadModel(await m.json(), await bin.arrayBuffer());
    return model;
  }
  go.addEventListener('click', async () => {
    if (running) return;
    const ids = tok.encode(prompt.value);
    if (!ids.length) { status.textContent = 'Type a prompt first.'; prompt.focus(); return; }
    running = true; go.disabled = true; stop.disabled = false; out.classList.add('busy');
    try {
      const mdl = await load();
      out.textContent = prompt.value;
      const opts = { temperature: +temp.value, topK: +topk.value, topP: +topp.value, seed: +seed.value || 0 };
      const it = MiniGPT.generate(mdl, ids, +len.value, opts), made = [], t0 = performance.now();
      for (const id of it) {
        if (!running) break;
        made.push(id);
        out.textContent = prompt.value + tok.decode(made);
        status.textContent = `${made.length} tokens · ${(made.length / ((performance.now() - t0) / 1000)).toFixed(0)} tokens per second, in this browser`;
        await new Promise(r => setTimeout(r, 0));   // let the page paint between tokens
      }
      status.textContent += running ? ' · done' : ' · stopped';
    } catch (e) {
      status.textContent = 'Generation failed: ' + e.message;
    } finally {
      running = false; go.disabled = false; stop.disabled = true; out.classList.remove('busy');
    }
  });
  stop.addEventListener('click', () => { running = false; });
  return h('figure', { class: 'card wide gen' },
    h('div', { class: 'card-head' }, h('div', {}, h('h3', { text: 'Write with the model' }),
      h('p', { class: 'sub', text: 'The trained weights run in your browser in plain JavaScript; no server, no API. Expect Shakespeare-shaped text, not sense.' }))),
    h('div', { class: 'gen-grid' }, h('div', { class: 'gen-left' }, prompt, h('div', { class: 'knobs' }, tK, kK, pK, nK, seedK),
      h('div', { class: 'row' }, go, stop)), h('div', { class: 'gen-right' }, out, status)));
}

(async function main() {
  let D;
  try { const r = await fetch('data.json'); if (!r.ok) throw new Error('HTTP ' + r.status); D = await r.json(); }
  catch (e) { document.getElementById('lede').textContent = 'Could not load the results file (' + e.message + '). Serve the docs folder over HTTP.'; return; }
  const tok = MiniGPT.makeTokenizer(D.merges), c = D.config;
  document.getElementById('lede').textContent =
    `A ${nf.format(D.parameters)}-parameter transformer language model with its own byte-pair tokenizer, written and trained from scratch in PyTorch on a laptop CPU.`;
  document.getElementById('foot').textContent = `Training text: ${D.corpus.name} (public domain), ${nf.format(D.corpus.characters)} characters. Built by S Harshni.`;

  const input = h('textarea', { 'aria-label': 'Text to tokenize' });
  input.value = 'To be, or not to be: that is the question.';
  const out = h('div', { class: 'tokens' }), count = h('p', { class: 'sub', style: 'margin-top:8px' });
  const retokenize = () => {
    const ids = tok.encode(input.value);
    out.replaceChildren(...ids.map(i => h('span', { title: 'token ' + i, text: tok.show(i) })));
    count.textContent = `${ids.length} tokens for ${input.value.length} characters (${(input.value.length / Math.max(ids.length, 1)).toFixed(2)} characters per token).`;
  };
  input.addEventListener('input', retokenize);

  const chart = h('div', { class: 'plot' });
  const rows = [['Unigram counts', D.baselines.unigram], ['Bigram counts', D.baselines.bigram], ['This transformer', { loss: D.best.val_loss, perplexity: D.best.perplexity }]];
  const table = h('table', {}, h('thead', {}, h('tr', {}, ['Model', 'Validation loss (nats per token)', 'Perplexity'].map((t, i) => h('th', { class: i ? 'num' : '', text: t })))),
    h('tbody', {}, rows.map(([n, v], i) => h('tr', { class: i === 2 ? 'best' : '' }, h('td', { text: n }), h('td', { class: 'num', text: v.loss.toFixed(3) }), h('td', { class: 'num', text: v.perplexity.toFixed(1) })))));

  const A = D.attention, heat = h('div', { class: 'table-box' });
  const pick = h('select', { 'aria-label': 'Layer and head' }, A.weights.flatMap((layer, l) => layer.map((_, k) => h('option', { value: l + ',' + k, text: `Layer ${l + 1}, head ${k + 1}` }))));
  const drawHeat = () => {
    const [l, k] = pick.value.split(',').map(Number), w = A.weights[l][k];
    heat.replaceChildren(h('table', { class: 'att' },
      h('thead', {}, h('tr', {}, h('th', {}), A.tokens.map(t => h('th', { text: t.replace(/\n/g, '\\n') })))),
      h('tbody', {}, w.map((row, i) => h('tr', {}, h('th', { text: A.tokens[i].replace(/\n/g, '\\n') }),
        row.map((v, j) => h('td', { title: j <= i ? `${v.toFixed(2)}` : 'masked', style: j <= i ? `background:color-mix(in srgb, var(--series-1) ${Math.round(v * 100)}%, var(--surface))` : '' })))))));
  };
  pick.addEventListener('change', drawHeat);

  document.getElementById('main').append(
    h('div', { class: 'tiles' }, [
      ['Parameters', nf.format(D.parameters), `${c.layers} layers, ${c.heads} heads, width ${c.width}, context ${c.context}`],
      ['Validation perplexity', D.best.perplexity.toFixed(1), `${D.baselines.bigram.perplexity.toFixed(1)} for a bigram model`],
      ['Vocabulary', nf.format(c.vocab_size), `byte-pair tokens, ${D.corpus.characters_per_token} characters each on average`],
      ['Training', `${Math.round(D.training.seconds / 60)} min`, `${nf.format(D.training.steps)} steps on CPU, best at step ${nf.format(D.best.step)}`],
    ].map(([l, v, n]) => h('div', { class: 'tile' }, h('div', { class: 'label', text: l }), h('div', { class: 'value', text: v }), h('div', { class: 'note', text: n })))),
    h('div', { class: 'grid' },
      generatorCard(tok),
      h('figure', { class: 'card wide' }, h('div', { class: 'card-head' }, h('div', {}, h('h3', { text: 'Tokenizer playground' }), h('p', { class: 'sub', text: 'Type anything. The text is split by the byte-pair merges learned from the training text; hover a token for its id.' }))), input, out, count),
      h('figure', { class: 'card' }, h('div', { class: 'card-head' }, h('div', {}, h('h3', { text: 'Loss during training' }), h('p', { class: 'sub', text: 'Cross-entropy by step. The gap that opens between the lines is the model starting to memorise a small corpus.' }))),
        h('div', { class: 'legend' }, h('span', {}, h('i', { style: 'background:var(--series-1)' }), 'Training'), h('span', {}, h('i', { style: 'background:var(--series-2)' }), 'Validation')), chart),
      h('figure', { class: 'card' }, h('div', { class: 'card-head' }, h('div', {}, h('h3', { text: 'Against counting baselines' }), h('p', { class: 'sub', text: 'On held-out text. Perplexity is how many tokens the model is, in effect, choosing between at each step.' }))), h('div', { class: 'table-box' }, table)),
      D.ablations ? h('figure', { class: 'card wide' }, h('div', { class: 'card-head' }, h('div', {}, h('h3', { text: 'What each part buys' }), h('p', { class: 'sub', text: `Five variants trained with the same data, seed and budget (${nf.format(D.ablations.steps)} steps each, so perplexities are higher than the full run). Shrinking the context and removing position information hurt most; extra heads make no difference at this size.` }))),
        h('div', { class: 'table-box' }, h('table', {}, h('thead', {}, h('tr', {}, ['Variant', 'Parameters', 'Validation loss', 'Perplexity'].map((t, i) => h('th', { class: i ? 'num' : '', text: t })))),
          h('tbody', {}, D.ablations.variants.map((v, i) => h('tr', { class: i === 0 ? 'best' : '' }, h('td', { text: v.variant }), h('td', { class: 'num', text: nf.format(v.parameters) }), h('td', { class: 'num', text: v.val_loss.toFixed(3) }), h('td', { class: 'num', text: v.perplexity.toFixed(1) }))))))) : null,
      h('figure', { class: 'card wide' }, h('div', { class: 'card-head' }, h('div', {}, h('h3', { text: 'What each token attends to' }), h('p', { class: 'sub', text: 'Rows are the token being computed, columns the earlier tokens it reads from. The upper triangle is empty: a token cannot see the future.' })), pick), heat),
      h('figure', { class: 'card wide' }, h('div', { class: 'card-head' }, h('div', {}, h('h3', { text: 'Sampling settings' }), h('p', { class: 'sub', text: 'The same prompt and model under different decoding settings. Distinct-2 is the share of token pairs that are not repeats, averaged over five samples.' }))),
        D.samples.map(x => h('div', { class: 'sample' }, h('b', { text: `${x.setting} · distinct-2 ${x.distinct_2.toFixed(2)}` }), x.text)))));
  retokenize(); drawHeat(); lossChart(chart, D.curve);
  addEventListener('resize', () => lossChart(chart, D.curve));
  const btn = document.getElementById('theme');
  const dark = () => (document.documentElement.dataset.theme || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light')) === 'dark';
  btn.textContent = dark() ? 'Light mode' : 'Dark mode';
  btn.addEventListener('click', () => { document.documentElement.dataset.theme = dark() ? 'light' : 'dark'; btn.textContent = dark() ? 'Light mode' : 'Dark mode'; });
})();
