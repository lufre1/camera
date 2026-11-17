let queue = [];      // current list: unlabeled (label mode) or labeled (review mode)
let idx = 0;         // current position within queue
let mode = 'label';  // 'label' (unlabeled queue) or 'review' (labeled frames)
let current = null;  // frame name being labeled
let boxes = [];      // [{x1,y1,x2,y2,cls}] in FULL-frame pixels
let curCls = 0;      // active class for new boxes: 0=shrimp, 1=snail
let sizeW = 200, sizeH = 110;   // point-mode box size (full-frame px)
let clip = document.body.dataset.initialClip || '';       // active clip name ('' = default in-domain set)
let fullW = 0, fullH = 0;       // raw frame size in px; boxes are stored in raw px
const DRAG_THRESH = 8;          // display px before a press becomes a drag

const img = document.getElementById('frame');
const cv = document.getElementById('overlay');
const ctx = cv.getContext('2d');

// /label/frame serves a downscaled preview, so naturalWidth is NOT the raw
// frame width — convert via fullW/fullH from /api/label/boxes (fall back to
// the image itself only if that fetch failed).
const frameW = () => fullW || img.naturalWidth;
const frameH = () => fullH || img.naturalHeight;
const scaleX = () => frameW() / cv.clientWidth;
const scaleY = () => frameH() / cv.clientHeight;

function syncCanvas() {
    if (!img.naturalWidth) return;
    cv.width = img.clientWidth;
    cv.height = img.clientHeight;
    draw();
}
function draw() {
    ctx.clearRect(0, 0, cv.width, cv.height);
    const sx = 1 / scaleX(), sy = 1 / scaleY();
    boxes.forEach((b, i) => {
        const x = b.x1 * sx, y = b.y1 * sy, w = (b.x2 - b.x1) * sx, h = (b.y2 - b.y1) * sy;
        const col = (b.cls === 1) ? '#4da6ff' : '#ff3b30';
        ctx.strokeStyle = col;
        ctx.lineWidth = 3;
        ctx.strokeRect(x, y, w, h);
        ctx.fillStyle = col;
        ctx.font = 'bold 16px Arial';
        ctx.fillText(String(i + 1), x + 4, Math.max(16, y - 6));
        ctx.fillStyle = '#fff';
        ctx.font = 'bold 15px Arial';
        ctx.fillText('×', x + w - 17, y + 17);   // delete marker
    });
    if (rubber) {
        ctx.strokeStyle = '#00e676';
        ctx.lineWidth = 2;
        ctx.setLineDash([6, 4]);
        ctx.strokeRect(rubber.x, rubber.y, rubber.w, rubber.h);
        ctx.setLineDash([]);
    }
}
let rubber = null, downPt = null;

cv.addEventListener('pointerdown', (e) => {
    downPt = [e.clientX, e.clientY];
    rubber = null;
    cv.setPointerCapture(e.pointerId);
});
cv.addEventListener('pointermove', (e) => {
    if (!downPt) return;
    const r = cv.getBoundingClientRect();
    const dx = e.clientX - downPt[0], dy = e.clientY - downPt[1];
    if (Math.hypot(dx, dy) > DRAG_THRESH) {
        rubber = { x: Math.min(downPt[0] - r.left, e.clientX - r.left),
                   y: Math.min(downPt[1] - r.top, e.clientY - r.top),
                   w: Math.abs(dx), h: Math.abs(dy) };
        draw();
    }
});
cv.addEventListener('pointerup', (e) => {
    if (!downPt) return;
    const r = cv.getBoundingClientRect();
    if (rubber) {
        // Box mode: exact dragged rectangle, display px -> full-frame px
        addBox(rubber.x * scaleX(), rubber.y * scaleY(),
               (rubber.x + rubber.w) * scaleX(), (rubber.y + rubber.h) * scaleY());
    } else {
        // × hit-test: click inside a box's delete marker removes just that box
        const sx = 1 / scaleX(), sy = 1 / scaleY();
        for (let i = boxes.length - 1; i >= 0; i--) {
            const b = boxes[i];
            const mx = b.x2 * sx - 11, my = b.y1 * sy + 9;
            if (Math.abs(e.clientX - r.left - mx) < 10 && Math.abs(e.clientY - r.top - my) < 10) {
                boxes.splice(i, 1);
                downPt = null; rubber = null; draw();
                return;
            }
        }
        // Point mode: centered preset box at the click (display -> full-frame)
        const fx = (e.clientX - r.left) * scaleX();
        const fy = (e.clientY - r.top) * scaleY();
        addBox(fx - sizeW / 2, fy - sizeH / 2, fx + sizeW / 2, fy + sizeH / 2);
    }
    downPt = null; rubber = null; draw();
});
function addBox(x1, y1, x2, y2) {
    const W = frameW(), H = frameH();
    boxes.push({ x1: Math.max(0, Math.min(x1, W)), y1: Math.max(0, Math.min(y1, H)),
                 x2: Math.max(0, Math.min(x2, W)), y2: Math.max(0, Math.min(y2, H)),
                 cls: curCls });
    draw();
}

async function loadQueue() {
    const snails = (mode === 'review' && document.getElementById('chkSnails').checked) ? '1' : '0';
    const pending = (mode === 'review' && document.getElementById('chkPending').checked) ? '1' : '0';
    let q = clip ? '?clip=' + encodeURIComponent(clip) : '';
    q += (q ? '&' : '?') + 'mode=' + mode + '&snails=' + snails + '&pending=' + pending;
    const d = await (await fetch('/api/label/frames' + q)).json();
    queue = d.frames;
    idx = 0;
    updateStatus(d);
    if (queue.length) loadFrameAt(0);
    else showDone(d);
}
function updateStatus(d) {
    const el = document.getElementById('status');
    const pos = queue.length ? (' — ' + (idx + 1) + ' / ' + queue.length) : '';
    const pend = (mode === 'review' && d.pending) ? ' · ⏳ ' + d.pending + ' need proofread' : '';
    if (current) el.innerText = current + pos + '  —  ' +
        d.labeled + ' labeled · ' + d.skipped + ' skipped · ' + queue.length + ' remaining' + pend;
    else el.innerText = 'loading…';
    const total = d.total || 1;
    document.getElementById('progressBar').style.width =
        (100 * (d.labeled + d.skipped) / total) + '%';
    document.getElementById('sizeLabel').innerText = sizeW + '×' + sizeH + 'px';
}
function showDone(d) {
    document.getElementById('stage').style.display = 'none';
    document.getElementById('done').style.display = 'block';
    if (mode === 'review') {
        document.getElementById('doneStats').innerText =
            document.getElementById('chkPending').checked
                ? 'All auto-seeded frames proofread 🎉'
                : 'No labeled frames to review in this set.';
    } else {
        document.getElementById('doneStats').innerText =
            'Dataset complete: ' + d.labeled + ' frames with shrimp, ' + d.skipped + ' negatives.';
    }
}
function loadFrameAt(i) {
    if (!queue.length) return;
    idx = Math.max(0, Math.min(i, queue.length - 1));
    loadFrame(queue[idx]);
}
function loadFrame(name) {
    current = name;
    boxes = [];
    fullW = fullH = 0;
    // No cache-buster: frame files are immutable, so the browser may cache
    // them by name and Prev/Next back to a seen frame is instant.
    img.src = '/label/frame/' + encodeURIComponent(name) +
        (clip ? '?clip=' + encodeURIComponent(clip) : '');
    document.getElementById('status').innerText = 'loading… ' + name;
    loadBoxes(name);   // always: the response carries the raw frame w/h
}
async function loadBoxes(name) {
    const q = clip ? '&clip=' + encodeURIComponent(clip) : '';
    try {
        const d = await (await fetch('/api/label/boxes?name=' +
            encodeURIComponent(name) + q)).json();
        fullW = d.w || img.naturalWidth;
        fullH = d.h || img.naturalHeight;
        boxes = d.boxes || [];
        syncCanvas();
    } catch (e) { boxes = []; }
}
function prev() {
    if (!queue.length) return;
    loadFrameAt(idx <= 0 ? queue.length - 1 : idx - 1);   // ← at image 1: jump to latest
}
function next() {
    if (!queue.length) return;
    loadFrameAt(idx >= queue.length - 1 ? 0 : idx + 1);   // → at the last image: jump to first
}
img.onload = () => { syncCanvas(); updateStatus({ labeled: 0, skipped: 0, total: 1 }); };
window.addEventListener('resize', syncCanvas);

async function save() {
    if (!current) return;
    if (!boxes.length) { alert('No boxes on this frame — add one, or use Skip.'); return; }
    const d = await (await fetch('/api/label/save', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: current, boxes, clip })
    })).json();
    if (d.status !== 'ok') { alert(d.message); return; }
    if (idx + 1 < queue.length) loadFrameAt(idx + 1);
    else loadQueue();
}
async function skip() {
    if (!current) return;
    const d = await (await fetch('/api/label/skip', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: current, clip })
    })).json();
    if (d.status !== 'ok') { alert(d.message); return; }
    if (idx + 1 < queue.length) loadFrameAt(idx + 1);
    else loadQueue();
}
async function capture(count) {
    const btns = [document.getElementById('btnCapture'),
                  document.getElementById('btnCapture5')];
    btns.forEach(b => b.disabled = true);   // a 5-shot burst takes ~12 s
    try {
        const d = await (await fetch('/api/label/capture', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ count: count || 1 })
        })).json();
        const names = d.names || (d.status === 'ok' ? [d.name] : []);
        if (d.skipped_dark) alert(d.skipped_dark + ' frame(s) too dark, not saved.');
        if (d.status === 'skipped') { alert(d.message); return; }
        if (names.length) {
            mode = 'label';
            document.getElementById('btnMode').innerText = 'Review labeled';
            const q = clip ? '?clip=' + encodeURIComponent(clip) : '';
            const d2 = await (await fetch('/api/label/frames' + q + (q ? '&' : '?') + 'mode=label')).json();
            queue = d2.frames;
            idx = 0;
            document.getElementById('done').style.display = 'none';
            document.getElementById('stage').style.display = 'inline-block';
            updateStatus(d2);
            const first = names.find(n => queue.includes(n));
            if (first) loadFrameAt(queue.indexOf(first));  // label the fresh frame(s) now
            else loadQueue();
        } else if (d.status !== 'ok') {
            alert(d.message || 'capture failed');
        }
    } finally {
        btns.forEach(b => b.disabled = false);
    }
}
document.getElementById('btnSave').onclick = save;
document.getElementById('btnSkip').onclick = skip;
document.getElementById('btnUndo').onclick = () => { boxes.pop(); draw(); };
document.getElementById('btnClear').onclick = () => { boxes = []; draw(); };
document.getElementById('btnClass').onclick = () => {
    curCls = (curCls === 1) ? 0 : 1;
    const b = document.getElementById('btnClass');
    b.style.background = (curCls === 1) ? '#4da6ff' : '#ff3b30';
    b.innerText = (curCls === 1) ? '🐌 Snail (1)' : '🦐 Shrimp (0)';
};
document.getElementById('btnCapture').onclick = () => capture(1);
document.getElementById('btnCapture5').onclick = () => capture(5);
document.getElementById('btnPrev').onclick = prev;
document.getElementById('btnNext').onclick = next;
document.getElementById('btnMode').onclick = () => {
    mode = (mode === 'label') ? 'review' : 'label';
    document.getElementById('btnMode').innerText =
        (mode === 'review') ? 'Label unlabeled' : 'Review labeled';
    document.getElementById('done').style.display = 'none';
    document.getElementById('stage').style.display = 'inline-block';
    loadQueue();
};
document.getElementById('chkSnails').onchange = () => {
    if (mode === 'review') loadQueue();
};
document.getElementById('chkPending').onchange = () => {
    if (mode === 'review') loadQueue();
};
document.getElementById('btnGrow').onclick = () => { sizeW += 10; sizeH = Math.round(sizeW * 0.55); updateSize(); };
document.getElementById('btnShrink').onclick = () => { sizeW = Math.max(40, sizeW - 10); sizeH = Math.round(sizeW * 0.55); updateSize(); };
function updateSize() {
    document.querySelectorAll('.preset').forEach(b => b.classList.remove('active'));
    document.getElementById('sizeLabel').innerText = sizeW + '×' + sizeH + 'px';
}
document.querySelectorAll('.preset').forEach(b => {
    b.onclick = () => {
        sizeW = +b.dataset.w; sizeH = +b.dataset.h;
        document.querySelectorAll('.preset').forEach(x => x.classList.remove('active'));
        b.classList.add('active');
        updateSize();
    };
});
document.addEventListener('keydown', (e) => {
    if (e.key === 'u' || e.key === 'U') { boxes.pop(); draw(); }
    else if (e.key === 'c' || e.key === 'C') { boxes = []; draw(); }
    else if (e.key === 't' || e.key === 'T') { document.getElementById('btnClass').click(); }
    else if (e.key === 's' || e.key === 'S') { skip(); }
    else if (e.key === 'ArrowLeft') { prev(); }
    else if (e.key === 'ArrowRight') { next(); }
    else if (e.key === 'Enter') { save(); }
});

// Clip selector: populate from /api/label/clips; switching reloads the queue.
const clipSel = document.getElementById('clipSel');
async function loadClips() {
    const d = await (await fetch('/api/label/clips')).json();
    const cur = clipSel.value || clip;   // honor the ?clip= pre-selection on first load
    clipSel.innerHTML = '<option value="">Default (in-domain raw)</option>' +
        '<option value="eval">Eval split (held-out)</option>' +
        (d.clips || []).map(c => '<option value="' + c + '">' + c + '</option>').join('');
    clipSel.value = cur;
    if (cur && cur !== clip) { clip = cur; }   // keep in sync if a clip was pre-selected
}
clipSel.onchange = () => {
    clip = clipSel.value;
    document.getElementById('done').style.display = 'none';
    document.getElementById('stage').style.display = 'inline-block';
    loadQueue();
};
document.getElementById('btnReload').onclick = () => { loadClips(); loadQueue(); };
loadClips();
loadQueue();

// Annotate: run a selected model over the current frame and pre-fill the boxes.
// The dropdown comes from /api/models?scope=annotate (registered 2-class models
// on disk — the same set /api/label/annotate accepts), so newly added models
// show up here automatically. Defaults to the live stream's model.
const annModel = document.getElementById('annModel');
fetch('/api/models?scope=annotate').then(r => r.json()).then(d => {
    const models = d.models || [];
    annModel.innerHTML = models.map(m =>
        '<option value="' + m.name + '">' + m.label + '</option>').join('');
    const cur = models.some(m => m.name === d.current);
    annModel.value = cur ? d.current : (models.length ? models[0].name : '');
}).catch(() => { annModel.innerHTML = ''; });
document.getElementById('annConfShrimp').value = 0.5;
document.getElementById('annConfSnail').value = 0.25;
document.getElementById('btnAnnotate').onclick = async () => {
    if (!current) return;
    const btn = document.getElementById('btnAnnotate');
    btn.disabled = true;
    try {
        const d = await (await fetch('/api/label/annotate', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                name: current, clip,
                model: annModel.value,
                conf_shrimp: parseFloat(document.getElementById('annConfShrimp').value),
                conf_snail: parseFloat(document.getElementById('annConfSnail').value)
            })
        })).json();
        if (d.status !== 'ok') { alert(d.message); return; }
        boxes = d.boxes || [];
        draw();
        document.getElementById('status').innerText =
            current + ' — ' + boxes.length + ' box(es) from ' + d.model;
    } catch (e) {
        alert('annotate failed: ' + e);
    } finally {
        btn.disabled = false;
    }
};
