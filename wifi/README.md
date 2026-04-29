# Wifi on PI
wifi on pi is unstable in mesh networks.

To reconnect after drop outs use following setup:

## setup

1. move `wifi_watchdog.sh` to `/usr/local/bin/`
2. make it executable: `sudo chmod +x /usr/local/bin/wifi_watchdog.sh`
3. `sudo crontab -e` and add `* * * * * /usr/local/bin/wifi_watchdog.sh` to the bottom

## Watching logs
with `cat /var/log/wifi_autopsy.log`
