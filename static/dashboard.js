        function setAIState(span, on) {
            span.dataset.on = on ? 'true' : 'false';
            span.innerText = on ? 'ON' : 'OFF';
            span.style.color = on ? 'green' : 'red';
        }

        async function syncAIState(span) {
            try {
                const r = await fetch('/api/ai_status');
                const d = await r.json();
                setAIState(span, !!d.ai_enabled);
            } catch (e) {
                // Server unreachable; leave the label as-is
            }
        }

        async function toggleAI() {
            const statusSpan = document.getElementById('ai_status');
            // Optimistic flip: respond immediately, then reconcile with the server
            setAIState(statusSpan, statusSpan.dataset.on !== 'true');
            try {
                const r = await fetch('/api/toggle_ai', { method: 'POST' });
                const d = await r.json();
                setAIState(statusSpan, !!d.ai_enabled);
            } catch (e) {
                // Request failed; reconcile back to the true server state
                await syncAIState(statusSpan);
            }
        }

        function switchModel() {
            const modelName = document.getElementById('model_select').value;
            const statusSpan = document.getElementById('model_status');
            statusSpan.innerText = "Loading " + modelName + "...";
            
            fetch('/api/switch_model', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ model: modelName })
            })
            .then(response => response.json())
            .then(data => {
                if (data.status === "success") {
                    statusSpan.innerText = "Loaded " + data.model;
                    syncConfSliders();
                } else {
                    statusSpan.innerText = "Error: " + (data.message || "unknown");
                }
            });
        }

        function setConfSlider(cls, v) {
            v = Number(v);
            const slider = document.getElementById(cls === 0 ? 'shrimp_conf_slider' : 'snail_conf_slider');
            const label = document.getElementById(cls === 0 ? 'shrimp_conf_value' : 'snail_conf_value');
            if (slider) slider.value = v;
            if (label) label.innerText = v.toFixed(2);
        }
        let _confTimers = {};
        function onConfInput(cls) {
            const slider = document.getElementById(cls === 0 ? 'shrimp_conf_slider' : 'snail_conf_slider');
            const label = document.getElementById(cls === 0 ? 'shrimp_conf_value' : 'snail_conf_value');
            const v = parseFloat(slider.value);
            label.innerText = v.toFixed(2);
            clearTimeout(_confTimers[cls]);
            _confTimers[cls] = setTimeout(() => {
                fetch('/api/det_conf', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ cls: cls, conf: v })
                }).catch(() => {});
            }, 300);
        }
        async function resetConf(cls) {
            try {
                await fetch('/api/det_conf', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ cls: cls, conf: null })
                });
                await syncConfSliders();
            } catch (e) {}
        }
        async function syncConfSliders() {
            try {
                const a = await (await fetch('/api/ai_status')).json();
                const c = a.conf || {};
                if (c.shrimp && c.shrimp.active != null) setConfSlider(0, c.shrimp.active);
                const snailRow = document.getElementById('snail_conf_row');
                const twoClass = (a.classes || 1) >= 2;
                if (snailRow) snailRow.style.display = twoClass ? '' : 'none';
                if (twoClass && c.snail && c.snail.active != null) setConfSlider(1, c.snail.active);
            } catch (e) {}
        }

        function setBar(id, pct) {
            const el = document.getElementById(id);
            if (!el) return;
            el.style.width = Math.max(0, Math.min(100, pct || 0)) + '%';
        }

        async function refreshStats() {
            try {
                const r = await fetch('/api/stats');
                const d = await r.json();

                document.getElementById('stat_cpu').innerText = d.cpu.toFixed(1) + '%';
                setBar('stat_cpu_bar', d.cpu);

                document.getElementById('stat_ram').innerText = d.mem_percent.toFixed(1) + '%';
                document.getElementById('stat_ram_detail').innerText =
                    d.mem_used_mb + ' / ' + d.mem_total_mb + ' MB';
                setBar('stat_ram_bar', d.mem_percent);

                const wifi = d.wifi || {};
                const wifiEl = document.getElementById('stat_wifi');
                const wifiDetail = document.getElementById('stat_wifi_detail');
                const wifiMeter = document.getElementById('stat_wifi_meter');
                if (wifi.connected) {
                    wifiEl.innerText = (wifi.quality_percent != null ? wifi.quality_percent + '%' : 'connected');
                    wifiEl.style.color = 'green';
                    const detail = [];
                    if (wifi.ssid) detail.push(wifi.ssid);
                    if (wifi.signal_dbm != null) detail.push(wifi.signal_dbm + ' dBm');
                    if (wifi.rx_mbps != null || wifi.tx_mbps != null)
                        detail.push((wifi.rx_mbps || 0).toFixed(0) + ' / ' + (wifi.tx_mbps || 0).toFixed(0) + ' Mbps');
                    wifiDetail.innerText = detail.join(' · ');
                    wifiMeter.classList.remove('meter-offline');
                    setBar('stat_wifi_bar', wifi.quality_percent);
                } else {
                    wifiEl.innerText = 'Not connected';
                    wifiEl.style.color = 'red';
                    wifiDetail.innerText = wifi.error ? ('Error: ' + wifi.error) : '';
                    wifiMeter.classList.add('meter-offline');
                    setBar('stat_wifi_bar', 0);
                }

                const tempRow = document.getElementById('stat_temp_row');
                if (d.temp_c != null) {
                    tempRow.style.display = '';
                    document.getElementById('stat_temp').innerText = d.temp_c.toFixed(1) + ' \u00B0C';
                } else {
                    tempRow.style.display = 'none';
                }
            } catch (e) {
                // Server temporarily unreachable; next tick retries
                console.error('stats refresh failed:', e);
            }
        }

        async function captureFrame() {
            const el = document.getElementById('capture_result');
            el.innerText = 'Capturing...';
            try {
                const r = await fetch('/capture');
                const d = await r.json();
                if (d.status === 'success') {
                    el.innerText = 'Saved ' + d.filename + ' (brightness ' + d.brightness + ')';
                } else if (d.status === 'skipped') {
                    el.innerText = 'Skipped: ' + d.message;
                } else {
                    el.innerText = 'Error: ' + d.message;
                }
            } catch (e) {
                el.innerText = 'Capture failed';
            }
        }

        async function refreshShrimp() {
            try {
                const r = await fetch('/api/shrimp_dets');
                const d = await r.json();
                document.getElementById('sd_active').innerText = d.active ? 'ON' : 'OFF';
                document.getElementById('sd_count').innerText = d.count;
                document.getElementById('sd_last').innerText =
                    d.last_update ? new Date(d.last_update * 1000).toLocaleTimeString() : '–';
                const cfg = d.config || {};
                const snailPart = (cfg.classes >= 2)
                    ? ' / snail ' + cfg.conf_snail_active : '';
                document.getElementById('sd_cfg').innerText =
                    'shrimp ' + (cfg.conf_shrimp_active != null ? cfg.conf_shrimp_active : cfg.conf) +
                    snailPart + ' / imgsz ' + cfg.imgsz +
                    ' / tiles ' + cfg.tiles.join('x');
            } catch (e) {
                // Server temporarily unreachable; next tick retries
            }
        }

        document.addEventListener('DOMContentLoaded', function() {
            refreshStats();
            setInterval(refreshStats, 5000);
            syncAIState(document.getElementById('ai_status'));
            refreshShrimp();
            setInterval(refreshShrimp, 5000);
            syncConfSliders();
        });
