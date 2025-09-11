import easyocr
import cv2
import numpy as np

def extract_text_from_image(image_path, languages=['vi']):
    """
    Extract text from an image using EasyOCR
    
    Args:
        image_path (str): Path to the image file
        languages (list): List of language codes (default: ['en'])
    
    Returns:
        list: List of detected text with bounding boxes and confidence scores
    """
    # Initialize EasyOCR reader
    reader = easyocr.Reader(languages)
    
    # Read the image
    image = cv2.imread(image_path)
    
    # Extract text
    results = reader.readtext(image)
    
    return results

def print_results(results):
    """Print OCR results in a readable format"""
    for (bbox, text, confidence) in results:
        print(f"Text: {text}")
        print(f"Confidence: {confidence:.2f}")
        print(f"Bounding Box: {bbox}")
        print("-" * 40)

if __name__ == "__main__":
    # Example usage
    image_path = r"C:\WorkSpace\OCRio\data\test\z6997414752657_cb2a835d921a55cf8be9bb503c4511f2.jpg"  # Replace with your image path
    
    try:
        results = extract_text_from_image(image_path)
        print_results(results)
    except Exception as e:
        print(f"Error: {e}")