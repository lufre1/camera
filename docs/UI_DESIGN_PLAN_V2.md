# UI redesign v2 — modern, slick dashboard

Branch: `design/harmonious-minimal-ui`. Reference: Figma Community
["Dashboard" by zmohamedalijinna](https://www.figma.com/community/file/1048559673287861086/dashboard)
(free dashboard template, Dec 2021).

Status: **implemented 2026-11-23** — all 43 tests pass; visual layer only
(sidebar shell, KPI cards, pill/switch styling via existing `data-on`),
no JS logic or route changes.

> Note: figma.com is bot-walled, so the preview image could not be fetched
> automatically. The plan below captures that file's design language (sidebar
> shell + top bar, KPI stat cards, one hero card, soft elevation, rounded
> corners, single accent, light + dark). Before implementing, duplicate the
> file in Figma and sample the exact palette / radii / spacing / shadow values
> from its styles panel; the token names below are where they land.

## The look we're going for

- **App shell**: fixed left sidebar (icon + label nav, brand on top, theme toggle
  at the bottom), slim top bar with page title + live status pill. Content area
  is a centered grid on a slightly tinted page background — cards float on it.
- **Dashboard as cards**: hero live-stream card (spans full width / 2 cols),
  then a row of compact **KPI cards** (CPU, RAM, WiFi, Temp: small icon, big
  tabular number, thin meter or delta), then Detection controls card, Shrimp
  status card, and quick links as icon buttons.
- **Elevation over borders**: soft layered shadows instead of 1px borders;
  cards lift slightly on hover (`translateY(-1px)` + deeper shadow).
- **Type & color**: Inter/system stack; 8px spacing grid; radius 12–16px;
  13px uppercase tracked labels; 24–28px bold values with `tabular-nums`.
  One indigo/violet accent (+ gradient on primary buttons and active nav),
  semantic colors only for status (ok/danger) and detections.
- **Dark theme is the star**: deep charcoal page (`~#0f1117`), elevated cards
  (`~#171a23`), hairline-free, accent gets a subtle glow; light theme keeps
  soft gray page + white cards. Both themes already switch via `data-theme`.
- **Micro-interactions**: 150–200ms ease transitions everywhere; the AI
  ON/OFF becomes an animated **switch**; status shown as a dot **pill**.

## Token additions in `static/theme.css` (names to fill from the Figma styles)

- `--radius-sm/md/lg` (8/12/16), `--space-*` (8px grid), `--sidebar-w` (232px,
  collapses to 64px icon rail under 900px)
- `--shadow-1/2/3` (resting / hover / raised), `--accent-grad` (primary button +
  active nav + meter fill)
- `--bg`, `--surface`, `--surface-2`, `--text`, `--text-dim`, `--accent`,
  `--ok`, `--danger`, detection colors — already exist, values get re-sampled
  (dark: page `#0f1117`, card `#171a23`, accent indigo `#6366f1`-ish;
  light: page `#f5f6fa`, card `#ffffff`, accent `#4f46e5`-ish)
- Type scale: `--fs-label` (12–13px, uppercase, letter-spacing), `--fs-value`
  (24–28px, weight 700), body 14px.

## Components (plain CSS classes in theme.css, no JS framework)

- `.shell` / `.sidebar` / `.topbar` / `.content` — replaces `_header.html`;
  one Jinja include `_shell.html` with `active_page` + `page_title` (nav icons:
  inline SVG or emoji, kept tiny).
- `.card` (raised surface, radius-lg, shadow-1, hover lift), `.kpi` (label +
  value + meter/delta), `.pill` (status dot + text, ok/danger), `.switch`
  (checkbox-based AI toggle, pure CSS animation — but see constraint below),
  `.icon-btn` for quick links.
- Dashboard grid: `grid-template-columns: repeat(12, 1fr)`; hero stream spans
  12, KPI row spans 3 each, detection/shrimp cards span 6; collapses to 1 col
  on narrow screens.
- `/cam`, `/pi3`: keep fullscreen video; crumb chip gets glass style
  (`backdrop-filter: blur`, translucent bg). `/label`, `/eval`, `/compare` move
  into the same shell so all pages feel like one app.

## Constraints (unchanged from v1)

- HTML/CSS only: no changes to `overlay.js` / `dashboard.js` / `label.js` /
  `eval.js` logic or element IDs; Flask routes untouched. The AI switch is a
  `<button>` with the same `toggleAI()` handler and `ai_status` span — styled
  as a switch via CSS (JS still sets `data-on` + text; we may add one line in
  `setAIState` to also set a class — only if strictly needed, prefer CSS
  attribute selectors on `data-on` which already exists).
- No dependencies, no build step. Vanilla CSS custom properties + the existing
  pre-paint `theme.js`.
- Tests: `/home/pi/cam/bin/python -m unittest discover -v` must stay green —
  keep the asserted strings (`href="/cam" class="preview-link"`,
  `<canvas id="shrimpOverlay"`, `/static/theme.css`, `data-initial-clip`, …).

## Steps

1. Sample values from the Figma file (duplicate → styles panel) and land them
   in `theme.css` tokens; dark palette first.
2. Build `_shell.html` (sidebar + topbar) and swap it into all six templates
   in place of `_header.html`.
3. Rebuild the dashboard grid: hero stream card → KPI cards (CPU/RAM/WiFi/Temp)
   → Detection card (switch, model select, conf sliders) → Shrimp card →
   quick links; Pi 3 stage as a second hero card side-by-side on wide screens.
4. Add component classes (`.kpi`, `.pill`, `.switch`, `.icon-btn`, meters with
   gradient fill) and apply to label/eval/compare bars.
5. Polish pass: focus-visible rings, hover lifts, transitions, glass crumb chip
   on `/cam` / `/pi3`.
6. Verify: unittest suite + render all six pages in light and dark; screenshot
   at 1280px and 800px widths.

## Acceptance criteria

- All six pages share the sidebar shell and token set; zero hard-coded hex
  outside `theme.css`.
- Dashboard at 1280px: stream hero on top, four KPI cards in one row, controls
  below — everything visible without scrolling at 800px height.
- Dark + light both feel "slick": elevation shadows, gradient accent, animated
  switch; toggle still persists and follows OS by default.
- 43 unittests pass; no JS/route changes; element IDs unchanged.
