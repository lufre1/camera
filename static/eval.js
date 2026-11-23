let frames = [];
let idx = 0;
const img = document.getElementById('frame');
const layers = {
    old: document.getElementById('layerOld'),
    new: document.getElementById('layerNew'),
    gt: document.getElementById('layerGt')
};
const chk = {
    old: document.getElementById('chkOld'),
    new: document.getElementById('chkNew'),
    gt: document.getElementById('chkGt')
};
const selOld = document.getElementById('selOld');
const selNew = document.getElementById('selNew');

function syncLayers() {
    for (const k of ['old', 'new', 'gt']) {
        layers[k].style.display = chk[k].checked ? 'block' : 'none';
    }
}
let blobUrls = {};
async function loadFrame() {
    const name = frames[idx];
    document.getElementById('status').innerText =
        (idx + 1) + ' / ' + frames.length + '  —  ' + name;
    img.src = '/eval/frame/' + encodeURIComponent(name) + '?t=' + Date.now();
    const errors = [];
    for (const k of ['old', 'new', 'gt']) {
        if (blobUrls[k]) { URL.revokeObjectURL(blobUrls[k]); blobUrls[k] = null; }
        let url = '/eval/annotated/' + encodeURIComponent(name) + '/' + k + '.png';
        if (k === 'gt') {
            url += '?t=' + Date.now();
        } else {
            const sel = k === 'old' ? selOld : selNew;
            url += '?model=' + encodeURIComponent(sel.value) + '&t=' + Date.now();
        }
        try {
            const res = await fetch(url);
            if (res.ok) {
                blobUrls[k] = URL.createObjectURL(await res.blob());
                layers[k].src = blobUrls[k];
            } else {
                layers[k].removeAttribute('src');
                errors.push(k + ': ' + (await res.text()).trim());
            }
        } catch (e) {
            layers[k].removeAttribute('src');
            errors.push(k + ': ' + e);
        }
    }
    if (errors.length) {
        document.getElementById('status').innerText += '   ⚠ ' + errors.join(' | ');
    }
}
async function init() {
    const d = await (await fetch('/api/eval/frames')).json();
    frames = d.frames;
    const md = await (await fetch('/api/models?scope=eval')).json();
    const models = md.models || [];
    const names = models.map(m => m.name);
    for (const sel of [selOld, selNew]) {
        sel.innerHTML = '';
        for (const m of models) {
            const o = document.createElement('option');
            o.value = m.name;
            o.textContent = m.label;
            sel.appendChild(o);
        }
    }
    selOld.value = names.includes('yolo11n.pt') ? 'yolo11n.pt' : (names[0] || '');
    selNew.value = names.includes('shrimp_snail_4tile_v7.pt') ? 'shrimp_snail_4tile_v7.pt' : (names[0] || '');
    selOld.onchange = loadFrame;
    selNew.onchange = loadFrame;
    if (!frames.length) { document.getElementById('status').innerText = 'no eval frames'; return; }
    syncLayers();
    loadFrame();
}
document.getElementById('btnPrev').onclick = () => { if (frames.length) { idx = (idx - 1 + frames.length) % frames.length; loadFrame(); } };
document.getElementById('btnNext').onclick = () => { if (frames.length) { idx = (idx + 1) % frames.length; loadFrame(); } };
for (const k of ['old', 'new', 'gt']) chk[k].onchange = syncLayers;
init();
