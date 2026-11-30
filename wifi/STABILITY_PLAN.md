# WiFi stability plan (proposed — not implemented)

Date: 2026-11-10. Status: **implemented 2026-11-23** — watchdog reworked
(no reboot escalation, carrier+IPv4 health check, LAN/WAN split logging),
`Lamarr-Antheil-Funk` pinned to 5 GHz BSSID `04:B4:FE:70:B1:39`, typo profile
`Lamharr-Antheil-Funk` deleted, `Wired connection 1` priority raised to 100,
logrotate added for `/var/log/wifi_autopsy.log`. Router-side steps (disable
band steering, static DHCP lease for the Pi) still manual on the Fritz!Box.
Related: `wifi/README.md` + `wifi_watchdog.sh` (installed at
`/usr/local/bin/wifi_watchdog.sh`, run every minute from root's crontab).

## Symptom

Intermittent total loss of connectivity: SSH (port 22) and the camera web
service (port 5000) both become unreachable for ~30 s up to several minutes.
Observed 2026-11-10: drops at 08:55, 09:19, 09:22, 09:36, 10:07; the 08:55
drop ended in a watchdog-triggered reboot (wtmp "crash"), so nothing was
reachable until sshd came up at 10:09:38.

## Why the watchdog/reboot exists

WiFi on this Pi has been unstable in the mesh network since at least
2026-04-25 (`/home/pi/network_monitor.log`), escalating to
`/var/log/wifi_autopsy.log`: **1,048 drop detections, 239 watchdog-caused
reboots** since 2026-04-28. The watchdog was the response to that.

Separately, freeze protection is deliberate and stays as-is:

- `/etc/systemd/system.conf`: `RuntimeWatchdogSec=14`,
  `RebootWatchdogSec=2min` (BCM2835 hw watchdog `/dev/watchdog0`) — protects
  the headless box against full freezes while it runs CPU YOLO inference.
- `python_camera_stream.service`: `Restart=always`.
- `/etc/crontab`: `0 0 * * * root reboot` (daily midnight reboot).

No kernel lockups found in any logs, but this layer is cheap insurance.
**Do not remove it.**

## Root cause of the drops

- SSID `Lamarr-Antheil-Funk` is broadcast by multiple BSSIDs on both bands
  (5 GHz `04:b4:fe:70:b1:38/39` @ 5300 MHz, 2.4 GHz `3c:a6:2f:9a:d3:47/48`
  @ 2437 MHz; 7 BSSIDs in `seen-bssids`) — dual-band Fritz!Box/mesh.
- Journal: **4,147 × `CTRL-EVENT-ASSOC-REJECT status_code=16`** (AP rejects
  re-association while it holds a stale session for the MAC on the other
  band) and **960 × `CTRL-EVENT-DISCONNECTED reason=3`** (DEAUTH_LEAVING —
  band-steering kick). The Pi roams between bands and gets stuck in a
  deauth/reject loop for 10–60 s.
- During the loop, ping to 192.168.178.1 fails -> watchdog fires -> its own
  "recovery" (`systemctl restart NetworkManager` + radio off/on) makes it
  worse -> sometimes "RECOVERY FAILED" -> **full reboot**.
- Drops self-heal in 10–60 s (autopsy log: 252× 10 s, 114× 15 s, ... only
  2× 55 s); NM autoconnect (`autoconnect-retries: -1`) handles it alone.
- Hardware is fine: signal −52 dBm, `throttled=0x0`, no undervoltage, no
  brcmfmac firmware crashes, power save already off (`wifi.powersave=2` in
  `/etc/NetworkManager/conf.d/default-wifi-powersave-on.conf`, `iw` confirms
  off). `eth0` is simply unplugged (NO-CARRIER).

## Plan

1. **Keep the freeze layer untouched** (hw watchdog 14 s/2 min, daily
   midnight reboot, `Restart=always`). Reboots should only come from a real
   system freeze.
2. **Neuter the network watchdog's reboot**: remove the `/sbin/reboot`
   escalation entirely. Change the health check from "ping the router" to
   "does wlan0 have carrier + IPv4?" (ping adds false alarms, e.g. router
   reboot or ICMP rate-limiting). If down: one gentle
   `nmcli device connect wlan0`, wait up to ~120 s, log outcome. Add a
   2-consecutive-failure debounce at the 1-minute cron cadence. Keep
   writing `/var/log/wifi_autopsy.log`, add logrotate (file is 14k lines
   and already contains NUL bytes).
3. **Fix the roaming loop client-side**: pin the `Lamarr-Antheil-Funk`
   profile to the 5 GHz BSSID (`802-11-wireless.bssid=04:B4:FE:70:B1:39`,
   `802-11-wireless.band=a`) so wpa_supplicant stops band-hopping into the
   deauth/reject storms. Delete the duplicate typo profile
   `Lamharr-Antheil-Funk` (autoconnect=yes, unused).
4. **Optional hardening**: plug in Ethernet — `Wired connection 1` profile
   already exists; set its `autoconnect-priority` above WiFi's so wired wins
   when both are up (most robust for a stationary camera). Router-side
   (Fritz!Box): disable band steering, static DHCP lease for the Pi's MAC
   so 192.168.178.22 never changes.
5. **Verify after implementing** (over the following days): DROP count in
   `wifi_autopsy.log` stops growing, zero "RECOVERY FAILED: Rebooting",
   `ASSOC-REJECT` count in the NetworkManager journal goes flat, uptime
   grows without reboots, SSH stays reachable.

## Not part of this issue

The camera app stopping the sensor when no viewer is connected
("stopping in 10s unless a viewer returns") is by design (lazy Picamera2
lifecycle), not a bug.

## 2026-11-29: daily reboot -> weekly

After the 2026-11-23 fix, drops collapsed (4 in 6 days vs 17–46/day before,
self-healing in 10–60 s) and the journal shows **zero** lockups ever — the
hw watchdog (RuntimeWatchdogSec=14 / RebootWatchdogSec=2min) is the layer
that actually covers real freezes. The daily `0 0 * * * reboot` in
`/etc/crontab` only added 00:00 downtime (camera stream + opencode server,
which does not auto-start) and once killed a background training-pack job.
Changed to **weekly Sunday 04:00** (`0 4 * * 0 root reboot`). Keep the hw
watchdog and `Restart=always` untouched.
