# capture images automatically
with user "pi" crontab:
`crontab -e`
add following call 
```
0 * * * * curl -s http://localhost:5000/capture
```

----- deprecated -----
`crontab -e`
```
0 7-23 * * * /usr/bin/python3 /home/pi/Desktop/capture_png_1.py
```
