import io
from PIL import Image
import numpy as np
from torchvision import transforms

def get_base_transforms(image_size=(224, 224)):
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

def preprocess_image(image_bytes_or_pil, image_size=(224, 224)):
    if isinstance(image_bytes_or_pil, bytes):
        image = Image.open(io.BytesIO(image_bytes_or_pil)).convert('RGB')
    elif isinstance(image_bytes_or_pil, Image.Image):
        image = image_bytes_or_pil.convert('RGB')
    else:
        raise ValueError("Unsupported image type")
        
    transform = get_base_transforms(image_size)
    tensor = transform(image).unsqueeze(0)
    return image, tensor

def read_dicom_file(dicom_bytes):
    try:
        import pydicom
        dicom = pydicom.dcmread(io.BytesIO(dicom_bytes))
        pixel_array = dicom.pixel_array
        
        # Normalize to 0-255
        pixel_array = pixel_array - np.min(pixel_array)
        if np.max(pixel_array) > 0:
            pixel_array = (pixel_array / np.max(pixel_array)) * 255.0
        pixel_array = pixel_array.astype(np.uint8)
        
        image = Image.fromarray(pixel_array).convert('RGB')
        return image
    except Exception as e:
        raise RuntimeError(f"Error reading DICOM image: {str(e)}")
