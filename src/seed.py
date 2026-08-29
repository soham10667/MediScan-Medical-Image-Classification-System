import os
import json
from PIL import Image, ImageDraw
import numpy as np

# Generate synthetic image files
classes = ["Normal", "Pneumonia"]
splits = ["train", "val", "test"]
np.random.seed(42)

for split in splits:
    for cls in classes:
        os.makedirs(f"data/{split}/{cls}", exist_ok=True)
        for i in range(10):
            img_arr = np.random.normal(120, 25, (224, 224)).astype(np.uint8)
            img = Image.fromarray(img_arr).convert('RGB')
            draw = ImageDraw.Draw(img)
            draw.ellipse([30, 30, 194, 194], outline=(180, 180, 180), width=3)
            draw.line([112, 20, 112, 200], fill=(200, 200, 200), width=4)
            if cls == "Pneumonia":
                draw.ellipse([60, 70, 110, 130], fill=(220, 220, 220))
            img.save(f"data/{split}/{cls}/{cls.lower()}_{i+1:03d}.png")

os.makedirs("outputs/gradcam", exist_ok=True)
for i in range(10):
    img = Image.new('RGB', (224, 224), color=(120, 120, 120))
    img.save(f"outputs/gradcam/sample_{i+1}_orig.png")
    img.save(f"outputs/gradcam/sample_{i+1}_overlay.png")

print("Created seed data successfully!")
