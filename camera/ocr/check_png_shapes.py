from PIL import Image
import os

directory = "/home/pi/Desktop/lcd_dataset/images/" 

for filename in os.listdir(directory):
    if filename.lower().endswith(".png"):
        path = os.path.join(directory, filename)
        try:
            with Image.open(path) as img:
                print(f"{filename}: {img.size} (width x height)")
        except Exception as e:
            print(f"Error reading {filename}: {e}")