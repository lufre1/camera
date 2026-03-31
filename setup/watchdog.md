#  setup watchdog
this prevents OOM errors and total freezes being undetected (adn treated)

## setup commands
add following lines to this file:
sudo nano /etc/systemd/system.conf

```toml
RuntimeWatchdogSec=14
RebootWatchdogSec=2min
```

## monitor commands
systemctl show | grep -i watchdog