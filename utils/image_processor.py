import cv2
import numpy as np
from PIL import Image
import os
from pathlib import Path

def load_and_preprocess_image(image_path: str, target_size=(224, 224)) -> np.ndarray:
    """
    Load and preprocess image for ML model.

    Args:
        image_path: Path to image file
        target_size: Target image dimensions for model

    Returns:
        Preprocessed numpy array ready for model input
    """
    try:
        # Read image
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not read image from {image_path}")

        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Resize to target size
        img = cv2.resize(img, target_size)

        # Normalize pixel values to [0, 1]
        img = img.astype('float32') / 255.0

        return img
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        return None

def get_image_info(image_path: str) -> dict:
    """Extract image metadata."""
    try:
        img = Image.open(image_path)
        return {
            'size': img.size,
            'format': img.format,
            'mode': img.mode,
            'path': image_path
        }
    except Exception as e:
        print(f"Error getting image info: {e}")
        return None

def enhance_image_for_detection(image_path: str) -> np.ndarray:
    """
    Apply contrast and brightness enhancement for better disease detection.

    Args:
        image_path: Path to image file

    Returns:
        Enhanced numpy array
    """
    img = cv2.imread(image_path)
    if img is None:
        return None

    # Convert to LAB color space for better contrast adjustment
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l = clahe.apply(l)

    # Merge channels
    enhanced = cv2.merge([l, a, b])
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

    return enhanced

def extract_green_pixels(image_path: str) -> np.ndarray:
    """
    Extract green pixels (plant leaves) from image for focused analysis.

    Returns:
        Binary mask with green pixels highlighted
    """
    img = cv2.imread(image_path)
    if img is None:
        return None

    # Convert to HSV for better green detection
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Define range for green color
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])

    # Create mask for green pixels
    mask = cv2.inRange(hsv, lower_green, upper_green)

    # Apply morphological operations to clean up mask
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    return mask

def validate_image_file(file_path: str, allowed_extensions={'jpg', 'jpeg', 'png', 'bmp'}) -> bool:
    """Validate if file is a valid image."""
    if not os.path.exists(file_path):
        return False

    ext = Path(file_path).suffix.lower().lstrip('.')
    return ext in allowed_extensions

def save_image(image_array: np.ndarray, output_path: str) -> bool:
    """Save numpy array as image file."""
    try:
        cv2.imwrite(output_path, image_array)
        return True
    except Exception as e:
        print(f"Error saving image: {e}")
        return False
