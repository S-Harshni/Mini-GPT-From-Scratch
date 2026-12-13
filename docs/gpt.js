// Mini GPT inference in plain JavaScript: the same maths as src/minigpt/model.py, run on the exported weights.
// Works in the browser (window.MiniGPT) and in Node (module.exports), so tests can compare it with PyTorch.
(function (root) {
  'use strict';

  // Byte-pair encoding, replaying the merges the Python tokenizer learned, in the order it learned them.
  function makeTokenizer(merges) {
    const rank = new Map(merges.map(([a, b], i) => [a + ',' + b, i]));
    const vocab = [...Array(256)].map((_, i) => [i]);
    merges.forEach(([a, b]) => vocab.push(vocab[a].concat(vocab[b])));
    const bytes = new TextEncoder(), text = new TextDecoder();
    function word(w) {
      let ids = [...bytes.encode(w)];
      while (ids.length > 1) {
        let best = Infinity, at = -1;
        for (let i = 0; i < ids.length - 1; i++) { const r = rank.get(ids[i] + ',' + ids[i + 1]); if (r !== undefined && r < best) { best = r; at = i; } }
        if (at < 0) break;
        const a = ids[at], b = ids[at + 1], out = [];
        for (let i = 0; i < ids.length; i++) { if (i < ids.length - 1 && ids[i] === a && ids[i + 1] === b) { out.push(256 + best); i++; } else out.push(ids[i]); }
        ids = out;
      }
      return ids;
    }
    return {
      encode: t => (t.match(/\s*\S+|\s+$/g) || []).flatMap(word),
      decode: ids => text.decode(new Uint8Array(ids.flatMap(i => vocab[i]))),
      show: id => text.decode(new Uint8Array(vocab[id])),
    };
  }

  // Abramowitz and Stegun 7.1.26, max error 1.5e-7: enough to match PyTorch's exact GELU.
  function erf(x) {
    const s = Math.sign(x); x = Math.abs(x);
    const t = 1 / (1 + 0.3275911 * x);
    return s * (1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x));
  }

  function loadModel(manifest, buffer) {
    const f = new Float32Array(buffer), c = manifest.config, W = c.width, H = c.heads, D = W / H;
    const T = name => { const m = manifest.tensors[name]; return f.subarray(m.offset, m.offset + m.shape.reduce((a, b) => a * b, 1)); };
    const blocks = [...Array(c.layers)].map((_, i) => {
      const p = `blocks.${i}.`;
      return {
        n1w: T(p + 'norm1.weight'), n1b: T(p + 'norm1.bias'), n2w: T(p + 'norm2.weight'), n2b: T(p + 'norm2.bias'),
        qkvW: T(p + 'attention.qkv.weight'), qkvB: T(p + 'attention.qkv.bias'), outW: T(p + 'attention.out.weight'), outB: T(p + 'attention.out.bias'),
        fc1W: T(p + 'mlp.0.weight'), fc1B: T(p + 'mlp.0.bias'), fc2W: T(p + 'mlp.2.weight'), fc2B: T(p + 'mlp.2.bias'),
      };
    });
    const tokE = T('tokens.weight'), posE = T('positions.weight'), nw = T('norm.weight'), nb = T('norm.bias');
    const usePos = c.use_positions !== false;

    // y = x W^T + b, PyTorch Linear layout: W is (out, in).
    function linear(x, w, b, nIn, nOut) {
      const y = new Float32Array(nOut);
      for (let o = 0; o < nOut; o++) { let s = b ? b[o] : 0; const r = o * nIn; for (let i = 0; i < nIn; i++) s += w[r + i] * x[i]; y[o] = s; }
      return y;
    }
    function layerNorm(x, w, b) {
      let m = 0; for (let i = 0; i < W; i++) m += x[i]; m /= W;
      let v = 0; for (let i = 0; i < W; i++) v += (x[i] - m) ** 2; v /= W;
      const r = 1 / Math.sqrt(v + 1e-5), y = new Float32Array(W);
      for (let i = 0; i < W; i++) y[i] = (x[i] - m) * r * w[i] + b[i];
      return y;
    }

    // A cache holds each layer's keys and values, so each new token costs one position, not the whole window.
    const newCache = () => ({ length: 0, k: blocks.map(() => []), v: blocks.map(() => []) });

    // Feed one token at the next position; returns logits for the token after it.
    function step(cache, id) {
      const pos = cache.length;
      if (pos >= c.context) throw new Error('context full');
      let x = new Float32Array(W);
      for (let i = 0; i < W; i++) x[i] = tokE[id * W + i] + (usePos ? posE[pos * W + i] : 0);
      blocks.forEach((B, l) => {
        const qkv = linear(layerNorm(x, B.n1w, B.n1b), B.qkvW, B.qkvB, W, 3 * W);
        cache.k[l].push(qkv.slice(W, 2 * W)); cache.v[l].push(qkv.slice(2 * W));
        const att = new Float32Array(W), K = cache.k[l], V = cache.v[l], n = K.length, sc = new Float32Array(n);
        for (let h = 0; h < H; h++) {
          const o = h * D; let mx = -Infinity;
          for (let j = 0; j < n; j++) { let s = 0; for (let d = 0; d < D; d++) s += qkv[o + d] * K[j][o + d]; sc[j] = s / Math.sqrt(D); if (sc[j] > mx) mx = sc[j]; }
          let z = 0; for (let j = 0; j < n; j++) { sc[j] = Math.exp(sc[j] - mx); z += sc[j]; }
          for (let j = 0; j < n; j++) { const p = sc[j] / z; for (let d = 0; d < D; d++) att[o + d] += p * V[j][o + d]; }
        }
        const a = linear(att, B.outW, B.outB, W, W);
        for (let i = 0; i < W; i++) x[i] += a[i];
        const hdn = linear(layerNorm(x, B.n2w, B.n2b), B.fc1W, B.fc1B, W, 4 * W);
        for (let i = 0; i < hdn.length; i++) hdn[i] = 0.5 * hdn[i] * (1 + erf(hdn[i] / Math.SQRT2));
        const m = linear(hdn, B.fc2W, B.fc2B, 4 * W, W);
        for (let i = 0; i < W; i++) x[i] += m[i];
      });
      cache.length++;
      return linear(layerNorm(x, nw, nb), tokE, null, W, c.vocab_size);   // tied output layer
    }

    // Logits after the last of `ids`, using only the final `context` tokens (the same sliding window as generate()).
    function logits(ids) {
      const cache = newCache(); let out = null;
      for (const id of ids.slice(-c.context)) out = step(cache, id);
      return out;
    }
    return { config: c, newCache, step, logits };
  }

  // Deterministic random numbers (mulberry32) so a seed reproduces a sample.
  function rng(seed) {
    let a = seed >>> 0;
    return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }

  // Same rules as filter_logits() in model.py: top-k keeps the k likeliest, top-p the smallest set reaching p.
  function probabilities(logits, { temperature = 1, topK = 0, topP = 1 } = {}) {
    const n = logits.length, order = [...Array(n).keys()].sort((a, b) => logits[b] - logits[a]);
    const keep = new Uint8Array(n);
    const k = topK > 0 ? Math.min(topK, n) : n;
    const z = logits.map(v => v / temperature), mx = z[order[0]];
    let total = 0; for (let i = 0; i < k; i++) total += Math.exp(z[order[i]] - mx);
    let before = 0;
    for (let i = 0; i < k; i++) {
      if (topP < 1 && before / total >= topP) break;
      keep[order[i]] = 1; before += Math.exp(z[order[i]] - mx);
    }
    const p = new Float64Array(n); let s = 0;
    for (let i = 0; i < n; i++) if (keep[i]) { p[i] = Math.exp(z[i] - mx); s += p[i]; }
    for (let i = 0; i < n; i++) p[i] /= s;
    return p;
  }

  function sample(logits, opts, random) {
    if (!opts.temperature) { let b = 0; for (let i = 1; i < logits.length; i++) if (logits[i] > logits[b]) b = i; return b; }
    const p = probabilities(logits, opts); let r = random(), last = 0;
    for (let i = 0; i < p.length; i++) { if (p[i] > 0) { last = i; r -= p[i]; if (r <= 0) return i; } }
    return last;
  }

  // Yields one token id at a time. Inside the window the cache grows; past it, the window slides and is recomputed.
  function* generate(model, prompt, newTokens, opts = {}) {
    const random = rng(opts.seed ?? 0), ids = prompt.slice(), ctx = model.config.context;
    let cache = model.newCache(), out = null;
    for (const id of ids.slice(-ctx)) out = model.step(cache, id);
    for (let t = 0; t < newTokens; t++) {
      const next = sample(out, opts, random);
      ids.push(next);
      yield next;
      if (cache.length < ctx) out = model.step(cache, next);
      else { cache = model.newCache(); for (const id of ids.slice(-ctx)) out = model.step(cache, id); }
    }
  }

  const api = { makeTokenizer, loadModel, probabilities, sample, generate, rng };
  if (typeof module === 'object' && module.exports) module.exports = api; else root.MiniGPT = api;
})(typeof self !== 'undefined' ? self : this);
