/* Draw the detection boxes in the browser instead of fetching a 2560x1440
 * transparent PNG several times a second. The canvas is fixed at 640x360 and
 * CSS-stretched over the video, so drawing is cheap and the server only serves
 * the tiny JSON payload it already exposes for /api/shrimp_dets. */
(function () {
  var DEFAULT_W = 2560, DEFAULT_H = 1440;
  var cv = null, ctx = null;

  function setup() {
    cv = document.getElementById('shrimpOverlay');
    if (!cv) return false;
    ctx = cv.getContext('2d');
    return true;
  }

  function draw(data) {
    if (!ctx) return;
    var frame = (data && data.frame) || [DEFAULT_W, DEFAULT_H];
    var sx = cv.width / (frame[0] || DEFAULT_W);
    var sy = cv.height / (frame[1] || DEFAULT_H);
    ctx.clearRect(0, 0, cv.width, cv.height);
    ctx.lineWidth = 6;
    ctx.font = '32px Arial';
    ctx.textBaseline = 'bottom';
    var dets = (data && data.detections) || [];
    for (var i = 0; i < dets.length; i++) {
      var d = dets[i];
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
    try {
      var r = await fetch('/api/shrimp_dets', { cache: 'no-store' });
      draw(await r.json());
    } catch (e) {
      /* server briefly unreachable; next tick retries */
    }
  }

  document.addEventListener('DOMContentLoaded', function () {
    if (!setup()) return;
    poll();
    setInterval(poll, 1000);
  });
})();
