let frames = [];
let idx = 0;
let split = '';
let loadSeq = 0;
const img = document.getElementById('frame');
const layers = {
    a: document.getElementById('layerA'),
    b: document.getElementById('layerB'),
    gt: document.getElementById('layerGt')
};
const chk = {
    a: document.getElementById('chkA'),
    b: document.getElementById('chkB'),
    gt: document.getElementById('chkGt')
};
const selA = document.getElementById('selA');
const selB = document.getElementById('selB');
const selSplit = document.getElementById('selSplit');
const statusEl = document.getElementById('status');
let blobUrls = {};

function syncLayers() {
    for (const k of ['a', 'b', 'gt']) {
        layers[k].style.display = chk[k].checked ? 'block' : 'none';
    }
}

function revoke(k) {
    if (blobUrls[k]) { URL.revokeObjectURL(blobUrls[k]); blobUrls[k] = null; }
}

// Fetch one overlay layer; resolves {k, blobUrl, count} or rejects with text.
async function fetchLayer(name, k) {
    let url = '/eval/annotated/' + encodeURIComponent(name) + '/' + k + '.png'
        + '?split=' + encodeURIComponent(split) + '&t=' + Date.now();
    if (k !== 'gt') {
        url += '&model=' + encodeURIComponent(k === 'a' ? selA.value : selB.value);
    }
    const res = await fetch(url);
    if (!res.ok) throw new Error(k.toUpperCase() + ': ' + (await res.text()).trim());
    return { k, blobUrl: URL.createObjectURL(await res.blob()),
             count: res.headers.get('X-Boxes') };
}

function prefetch(name) {
    // Warm the server-side cache for the next frame; failures are ignored.
    if (!name) return;
    for (const k of ['a', 'b', 'gt']) {
        if (chk[k].checked) fetchLayer(name, k).catch(() => {});
    }
}

async function loadFrame() {
    if (!frames.length) return;
    const seq = ++loadSeq;
    const name = frames[idx];
    statusEl.innerText = (idx + 1) + ' / ' + frames.length + '  —  ' + name + '   loading…';
    // Static file: no cache-buster, the browser reuses its cache / gets a 304.
    img.src = '/eval/frame/' + encodeURIComponent(name) + '?split=' + encodeURIComponent(split);
    const keys = ['a', 'b', 'gt'].filter(k => chk[k].checked);
    // All layers in parallel; each result carries its key either way.
    const results = await Promise.all(keys.map(k =>
        fetchLayer(name, k).then(v => ({ k, ...v }), e => ({ k, error: String(e) }))));
    if (seq !== loadSeq) {
        // A newer navigation superseded this one; only the cache warming mattered.
        for (const r of results) {
            if (r.blobUrl) URL.revokeObjectURL(r.blobUrl);
        }
        return;
    }
    const counts = {};
    const errors = [];
    for (const k of ['a', 'b', 'gt']) revoke(k);
    for (const r of results) {
        if (r.blobUrl) {
            blobUrls[r.k] = r.blobUrl;
            layers[r.k].src = r.blobUrl;
            counts[r.k] = r.count;
        } else {
            errors.push(r.error);
        }
    }
    for (const k of ['a', 'b', 'gt']) {
        if (!(k in counts)) layers[k].removeAttribute('src');
    }
    let text = (idx + 1) + ' / ' + frames.length + '  —  ' + name;
    const c = ['a', 'b', 'gt'].filter(k => k in counts)
        .map(k => (k === 'gt' ? 'GT' : 'Model ' + k.toUpperCase()) + ': ' + counts[k]);
    if (c.length) text += '   ·   ' + c.join('  ·  ');
    if (errors.length) text += '   ⚠ ' + errors.join(' | ');
    statusEl.innerText = text;
    prefetch(frames[(idx + 1) % frames.length]);
}

async function loadFrames() {
    const d = await (await fetch('/api/eval/frames' +
        (split ? '?split=' + encodeURIComponent(split) : ''))).json();
    frames = d.frames || [];
    split = d.split;
    selSplit.innerHTML = '';
    for (const s of d.splits || []) {
        const o = document.createElement('option');
        o.value = s.name;
        o.textContent = s.name + ' (' + s.count + ')';
        selSplit.appendChild(o);
    }
    selSplit.value = split;
    idx = 0;
    if (!frames.length) { statusEl.innerText = 'no eval frames in ' + split; return; }
    loadFrame();
}

async function init() {
    const md = await (await fetch('/api/models?scope=eval')).json();
    const models = md.models || [];
    const names = models.map(m => m.name);
    for (const sel of [selA, selB]) {
        sel.innerHTML = '';
        for (const m of models) {
            const o = document.createElement('option');
            o.value = m.name;
            o.textContent = m.label;
            sel.appendChild(o);
        }
    }
    // A = pre-fine-tune baseline, B = whatever is live right now.
    selA.value = names.includes('yolo11n.pt') ? 'yolo11n.pt' : (names[0] || '');
    selB.value = names.includes(md.current) ? md.current
        : (names.includes('shrimp_snail_4tile_v7.pt') ? 'shrimp_snail_4tile_v7.pt'
                                                       : (names[0] || ''));
    selA.onchange = loadFrame;
    selB.onchange = loadFrame;
    selSplit.onchange = () => { split = selSplit.value; loadFrames(); };
    syncLayers();
    await loadFrames();
}

function step(d) {
    if (frames.length) { idx = (idx + d + frames.length) % frames.length; loadFrame(); }
}
document.getElementById('btnPrev').onclick = () => step(-1);
document.getElementById('btnNext').onclick = () => step(1);
document.addEventListener('keydown', e => {
    if (e.key === 'ArrowLeft') step(-1);
    else if (e.key === 'ArrowRight') step(1);
});
for (const k of ['a', 'b', 'gt']) chk[k].onchange = syncLayers;
init();
