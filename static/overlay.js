/* Draw the detection boxes in the browser instead of fetching a 2560x1440
 * transparent PNG several times a second. The canvas is fixed at 640x360 and
 * CSS-stretched over the video, so drawing is cheap and the server only serves
 * the tiny JSON payload it already exposes for /api/shrimp_dets.
 *
 * 2026-11-07 anti-flicker: even with the server publishing merged, tracker-held
 * box sets, a poll can land on an empty moment (AI just toggled, pass boundary).
 * So the client keeps the last non-empty set for HOLD_MS and EMA-smooths box
 * corners toward each new position (ALPHA) — boxes survive one-pass dropouts
 * and glide with the shrimp instead of blinking or jumping. */
(function () {
  var DEFAULT_W = 2560, DEFAULT_H = 1440;
  var HOLD_MS = 1500;   // keep drawing the last non-empty set this long
  var ALPHA = 0.7;      // corner EMA factor: 1 = snap to new box, lower = smoother
  var POLL_MS = 500;    // payload is tiny; 2 Hz keeps the smoothing responsive
  var cv = null, ctx = null;
  var held = [];        // last non-empty detections
  var heldAt = 0;       // performance.now() when held was last refreshed
  var shown = [];       // currently drawn (smoothed) boxes
  var busy = false;

  function setup() {
    cv = document.getElementById('shrimpOverlay');
    if (!cv) return false;
    ctx = cv.getContext('2d');
    return true;
  }

  function iou(a, b) {
    var iw = Math.min(a[4], b[4]) - Math.max(a[2], b[2]);
    var ih = Math.min(a[5], b[5]) - Math.max(a[3], b[3]);
    if (iw <= 0 || ih <= 0) return 0;
    var inter = iw * ih;
    var union = (a[4] - a[2]) * (a[5] - a[3]) + (b[4] - b[2]) * (b[5] - b[3]) - inter;
    return union > 0 ? inter / union : 0;
  }

  function smooth(dets) {
    // Greedy IoU match (same class) against the previously drawn boxes, then
    // EMA the corners toward the new position; unmatched boxes appear as-is.
    var next = [];
    var used = {};
    for (var i = 0; i < dets.length; i++) {
      var d = dets[i], best = -1, bestIou = 0.2;
      for (var j = 0; j < shown.length; j++) {
        if (used[j] || shown[j][1] !== d[1]) continue;
        var v = iou(d, shown[j]);
        if (v > bestIou) { bestIou = v; best = j; }
      }
      if (best >= 0) {
        used[best] = true;
        var s = shown[best];
        next.push([d[0], d[1],
                   s[2] + ALPHA * (d[2] - s[2]), s[3] + ALPHA * (d[3] - s[3]),
                   s[4] + ALPHA * (d[4] - s[4]), s[5] + ALPHA * (d[5] - s[5])]);
      } else {
        next.push([d[0], d[1], d[2], d[3], d[4], d[5]]);
      }
    }
    shown = next;
    return next;
  }

  function draw(data) {
    if (!ctx) return;
    if (data && data.active === false) {
      // AI toggle off (or detection inactive): clear immediately, no hold.
      held = [];
      heldAt = 0;
      shown = [];
      ctx.clearRect(0, 0, cv.width, cv.height);
      return;
    }
    var frame = (data && data.frame) || [DEFAULT_W, DEFAULT_H];
    var sx = cv.width / (frame[0] || DEFAULT_W);
    var sy = cv.height / (frame[1] || DEFAULT_H);
    var dets = (data && data.detections) || [];
    var now = performance.now();
    if (dets.length > 0) {
      held = dets;
      heldAt = now;
    } else if (now - heldAt >= HOLD_MS) {
      held = [];   // hold expired: clear (smooth([]) empties `shown`)
    }
    var boxes = smooth(dets.length > 0 ? dets : held);
    ctx.clearRect(0, 0, cv.width, cv.height);
    ctx.lineWidth = 6;
    ctx.font = '32px Arial';
    ctx.textBaseline = 'bottom';
    for (var i = 0; i < boxes.length; i++) {
      var d = boxes[i];
      var conf = d[0], cls = d[1], x1 = d[2], y1 = d[3], x2 = d[4], y2 = d[5];
      var color = (cls === 0) ? '#ff3b30' : '#4da6ff';
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);
      ctx.fillText((cls === 0 ? 'shrimp ' : 'snail ') + Number(conf).toFixed(2),
                   x1 * sx, Math.max(32, y1 * sy - 8));
    }
  }

  window.drawShrimpOverlay = draw;

  async function poll() {
    if (busy) return;   // don't stack fetches if a tick is slow
    busy = true;
    try {
      var r = await fetch('/api/shrimp_dets', { cache: 'no-store' });
      draw(await r.json());
    } catch (e) {
      /* server briefly unreachable; next tick retries */
    } finally {
      busy = false;
    }
  }

  document.addEventListener('DOMContentLoaded', function () {
    if (!setup()) return;
    poll();
    setInterval(poll, POLL_MS);
  });
})();
