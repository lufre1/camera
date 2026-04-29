#!/bin/bash
ROUTER_IP="192.168.178.1"
LOG_FILE="/var/log/wifi_autopsy.log"

if ! ping -c 3 $ROUTER_IP &> /dev/null; then
    echo "🚨 DROP DETECTED: $(date)" >> $LOG_FILE

    # 1. Capture State (Hardware & NetworkManager)
    dmesg | tail -n 20 | grep -iE 'wlan0|brcmfmac|voltage' >> $LOG_FILE
    journalctl -u NetworkManager --since "2 minutes ago" --no-pager | tail -n 10 >> $LOG_FILE

    # 2. Recovery
    systemctl restart NetworkManager
    nmcli radio wifi off && sleep 2 && nmcli radio wifi on

    # 3. Wait up to 60 seconds for an IP
    for i in {1..12}; do
        if ip addr show wlan0 | grep -q "inet "; then
            echo "[RECOVERY] IP obtained after $((i*5))s" >> $LOG_FILE
            break
        fi
        sleep 5
    done

    # 4. Final Verification
    if ping -c 3 $ROUTER_IP &> /dev/null; then
        echo "✅ RECOVERY SUCCESS: $(date)" >> $LOG_FILE
    else
        echo "❌ RECOVERY FAILED: Rebooting..." >> $LOG_FILE
        /sbin/reboot
    fi
fi
