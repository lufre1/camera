# UI redesign plan — harmonious, minimal, dark mode

Branch: `design/harmonious-minimal-ui` (this document is the plan; implementation follows on this branch).

Status: **implemented 2026-11-23** — all 43 tests pass; visual layer only, no JS/route changes.

## Current state (what hurts glanceability today)

| Page | Template | Styling today |
|---|---|---|
| `/` dashboard | `templates/index.html` + `static/dashboard.css` | Light `#f4f4f9`, heavy inline styles, 3 floating `.controls` cards, 5 different button colors (blue/green/purple/teal/pink/gray), stream buried below the controls |
| `/cam`, `/pi3` | `templates/cam.html`, `pi3.html` | Ad-hoc inline `<style>`, near-black stage, own breadcrumb chip |
| `/compare` | `templates/compare.html` | Inline `<style>`, dark, own link color |
| `/label`, `/eval` | `templates/label.html`, `eval.html` | Dark via shared `static/theme.css` — the **only** dark pages |

Net effect: two visual languages (light dashboard vs. dark tools), no shared tokens, and the dashboard shows controls before the live stream — the opposite of "overview at a glance".

## Goal

One minimal design system across all six pages: calm surfaces, one accent color, stream-first dashboard, and dark mode everywhere (OS default + manual toggle).

## Design tokens — single source of truth in `static/theme.css`

- CSS custom properties: `--bg`, `--surface`, `--surface-2`, `--text`, `--text-dim`, `--border`, `--accent`, `--on-accent`, `--danger`, `--radius`, `--gap`, `--maxw`.
- Light values on `:root`; dark values under `[data-theme="dark"]` **and** `@media (prefers-color-scheme: dark)` when no explicit choice is stored.
- Theme chosen by a tiny inline `<head>` script reading `localStorage("theme")` and setting `data-theme` before first paint (no flash). A toggle button in the shared header flips and persists it.
- Palette: neutral gray surfaces + **one** blue accent (the `#4da6ff` family already used on dark pages) + one danger red. All rainbow buttons on the dashboard collapse into `primary` (accent) and `secondary` (neutral) variants.
- Type: system font stack, three roles (title / label / body), tabular numbers for stat values.

## Layout

- New shared Jinja include `templates/_header.html`: page title, nav (Dashboard · Cam · Label · Eval · Compare), theme toggle. Included by all six templates.
- Dashboard (`index.html` + `dashboard.css`): single column, max-width ~960px, order = **header → live stream stage → one control card** (grouped rows: Detection, Model, System stats, Shrimp stats) → Pi 3 stage. All inline styles removed; stat meters become compact chips in a grid. Stream borders go from `3px solid #333` to `1px solid var(--border)` with `var(--radius)`.
- `/cam` / `/pi3`: keep the fullscreen black stage with a floating token-based breadcrumb chip (`.crumb` in `theme.css`); no header bar on fullscreen pages.
- `/label` / `/eval` / `/compare`: replace hard-coded hex values with the same tokens so light mode works there too; keep their current dark-first feel via the media query.

## Scope guardrails (YAGNI)

- HTML/CSS only. No changes to `overlay.js`, `dashboard.js`, `label.js`, `eval.js` logic or element IDs; Flask routes in `stream_app/` untouched.
- No new dependencies, no build step — vanilla CSS custom properties + one inline init script.

## Steps

1. `static/theme.css` → token definitions (light + dark), theme-init snippet, base element styles.
2. `templates/_header.html` → shared header/nav/toggle include; wire into all six templates.
3. `index.html` + `dashboard.css` → stream-first single-column layout, token-based, inline styles removed.
4. `cam.html`, `pi3.html`, `compare.html` → inline `<style>` replaced by tokens + header.
5. `label.html`, `eval.html` + `label.js`/`eval.js` CSS hooks → literal colors swapped for tokens.
6. Verify.

## Acceptance criteria

- No hard-coded hex colors outside `theme.css` in any template or static CSS.
- Dashboard: live stream visible above the fold on an ≥800px-wide viewport; all controls in one card.
- Dark mode: follows OS by default; header toggle overrides, persists across pages via `localStorage`, no flash on load.
- `/home/pi/cam/bin/python -m unittest discover -v` passes (route/overlay tests unchanged).
- No JS behavior or route changes — visual layer only.
