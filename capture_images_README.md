# capture images automatically
with user "pi" crontab:
`crontab -e`
```
0 7-23 * * * /usr/bin/python3 /home/pi/Desktop/capture_png_1.py
```