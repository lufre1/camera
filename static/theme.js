/* theme.js — loaded synchronously in <head> on every page.
   Sets data-theme on <html> before first paint (no flash): the stored
   choice wins, otherwise the OS preference. The header toggle flips and
   persists the choice. */
(function () {
    var KEY = "theme";
    function stored() {
        try {
            var s = localStorage.getItem(KEY);
            if (s === "light" || s === "dark") return s;
        } catch (e) { /* private mode etc. */ }
        return null;
    }
    function resolve() {
        var s = stored();
        if (s) return s;
        return (window.matchMedia &&
                window.matchMedia("(prefers-color-scheme: dark)").matches)
            ? "dark" : "light";
    }
    document.documentElement.dataset.theme = resolve();

    document.addEventListener("DOMContentLoaded", function () {
        var btn = document.getElementById("themeToggle");
        if (!btn) return;
        function paint() {
            btn.textContent =
                document.documentElement.dataset.theme === "dark" ? "☀ Light" : "☾ Dark";
        }
        btn.addEventListener("click", function () {
            var next = document.documentElement.dataset.theme === "dark"
                ? "light" : "dark";
            document.documentElement.dataset.theme = next;
            try { localStorage.setItem(KEY, next); } catch (e) {}
            paint();
        });
        paint();
    });
})();
