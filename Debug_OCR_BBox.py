"""
Debug script để kiểm tra bbox cropping và tìm ra vấn đề
"""

import cv2
import numpy as np
from Test2 import PaddleOCR
import os

def debug_bbox_issue():
    """Debug việc crop bbox và OCR"""
    
    # Initialize OCR
    ocr = PaddleOCR()
    
    # Test image
    image_path = r"C:\WorkSpace\OCRio\data\test\01HM00013944_img_1_f6b82855.png"
    
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Cannot load image: {image_path}")
        return
    
    h, w = image.shape[:2]
    print(f"Image dimensions: {w}x{h}")
    
    # First, let's see what PaddleOCR detects on full image
    print("\n=== FULL IMAGE OCR RESULTS ===")
    full_result = ocr.extract_text_with_coordinates(image)
    
    print(f"Found {len(full_result)} text regions in full image:")
    for i, result in enumerate(full_result):
        text = result.get('text', '')
        bbox = result.get('bbox', [])
        conf = result.get('confidence', 0)
        print(f"  {i+1}. '{text}' at {bbox} (conf: {conf:.3f})")
    
    # Get actual detected regions
    print(f"\n=== PADDLEOCR DETECTED REGIONS ===")
    detection_result = ocr.detect_only(image_path)
    paddle_regions = detection_result.get('text_regions', [])
    
    print(f"PaddleOCR detected {len(paddle_regions)} regions:")
    for i, region in enumerate(paddle_regions):
        if isinstance(region, list) and len(region) >= 4:
            # Convert polygon to bbox
            x_coords = [point[0] for point in region]
            y_coords = [point[1] for point in region]
            bbox = [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]
            print(f"  Region {i+1}: polygon {region} -> bbox {bbox}")
        else:
            print(f"  Region {i+1}: {region}")
    
    # Test with actual detected bboxes
    if full_result:
        print(f"\n=== TESTING WITH ACTUAL DETECTED BBOXES ===")
        
        for i, result in enumerate(full_result[:3]):  # Test first 3 regions
            bbox = result.get('bbox', [])
            expected_text = result.get('text', '')
            
            if len(bbox) == 4:
                print(f"\nTesting region {i+1}: {bbox}")
                print(f"Expected text: '{expected_text}'")
                
                # Crop the region manually
                x1, y1, x2, y2 = bbox
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
                
                cropped = image[y1:y2, x1:x2]
                print(f"Cropped size: {cropped.shape}")
                
                if cropped.size > 0:
                    # Save cropped image for inspection
                    crop_path = f"C:/WorkSpace/OCRio/data/test/crop_{i}_debug.jpg"
                    cv2.imwrite(crop_path, cropped)
                    print(f"Saved crop to: {crop_path}")
                    
                    # Try OCR on cropped region
                    try:
                        ocr_result = ocr.scan_single_bbox(image_path, bbox)
                        texts = ocr_result.get('texts', [])
                        print(f"OCR result: {texts}")
                        
                        if not texts:
                            print("  No text found - trying different approaches...")
                            
                            # Try direct OCR on cropped image
                            direct_result = ocr.extract_text_with_coordinates(cropped)
                            print(f"  Direct OCR on crop: {direct_result}")
                            
                            # Try with padding
                            padded_bbox = [x1-10, y1-10, x2+10, y2+10]
                            padded_bbox = [max(0, padded_bbox[0]), max(0, padded_bbox[1]), 
                                         min(w, padded_bbox[2]), min(h, padded_bbox[3])]
                            print(f"  Trying with padding: {padded_bbox}")
                            
                            padded_result = ocr.scan_single_bbox(image_path, padded_bbox)
                            padded_texts = padded_result.get('texts', [])
                            print(f"  Padded result: {padded_texts}")
                        
                    except Exception as e:
                        print(f"  Error in OCR: {e}")
    
    # Test with some manual bboxes that should contain text
    print(f"\n=== TESTING WITH MANUAL BBOXES ===")
    
    # Based on the full OCR results, let's try some reasonable bboxes
    manual_test_bboxes = [
        # Try different areas where we know there's text
        [100, 50, 500, 100],   # Top area - should contain "CONG HOA XA HOI..."
        [100, 100, 600, 150],  # Title area  
        [100, 200, 300, 250],  # Field labels
        [300, 200, 600, 250],  # Field values
        [100, 300, 400, 350],  # More fields
    ]
    
    for i, bbox in enumerate(manual_test_bboxes):
        print(f"\nTesting manual bbox {i+1}: {bbox}")
        
        x1, y1, x2, y2 = bbox
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        
        cropped = image[y1:y2, x1:x2]
        print(f"Cropped size: {cropped.shape}")
        
        if cropped.size > 0:
            # Save for inspection
            crop_path = f"C:/WorkSpace/OCRio/data/test/manual_crop_{i}.jpg"
            cv2.imwrite(crop_path, cropped)
            
            # Try OCR
            result = ocr.scan_single_bbox(image_path, bbox)
            texts = result.get('texts', [])
            print(f"OCR result: {texts}")
            
            # Also try direct OCR on cropped region
            direct_result = ocr.extract_text_with_coordinates(cropped)
            print(f"Direct OCR: {[r.get('text', '') for r in direct_result]}")
    
    # Create visualization showing all detected regions
    print(f"\n=== CREATING VISUALIZATION ===")
    create_debug_visualization(image, full_result, paddle_regions, image_path)

def create_debug_visualization(image, ocr_results, paddle_regions, image_path):
    """Create visualization showing detected regions"""
    
    vis_image = image.copy()
    
    # Draw PaddleOCR regions in blue
    for i, region in enumerate(paddle_regions):
        if isinstance(region, list) and len(region) >= 4:
            # Convert polygon to points
            points = np.array(region, dtype=np.int32)
            cv2.polylines(vis_image, [points], True, (255, 0, 0), 2)
            
            # Add region number
            center_x = int(np.mean([p[0] for p in region]))
            center_y = int(np.mean([p[1] for p in region]))
            cv2.putText(vis_image, f"P{i+1}", (center_x, center_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
    
    # Draw OCR results in green
    for i, result in enumerate(ocr_results):
        bbox = result.get('bbox', [])
        text = result.get('text', '')
        
        if len(bbox) == 4:
            x1, y1, x2, y2 = bbox
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Add text label
            label = f"O{i+1}: {text[:20]}..." if len(text) > 20 else f"O{i+1}: {text}"
            cv2.putText(vis_image, label, (x1, y1-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    
    # Add legend
    cv2.putText(vis_image, "Blue: PaddleOCR Detection, Green: OCR with Text", 
               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Save visualization
    output_path = image_path.replace('.png', '_debug_visualization.jpg')
    cv2.imwrite(output_path, vis_image)
    print(f"Debug visualization saved to: {output_path}")

def test_different_bbox_sizes():
    """Test với các kích thước bbox khác nhau"""
    
    ocr = PaddleOCR()
    image_path = r"C:\WorkSpace\OCRio\data\test\01HM00013944_img_1_f6b82855.png"
    
    image = cv2.imread(image_path)
    h, w = image.shape[:2]
    
    print(f"\n=== TESTING DIFFERENT BBOX SIZES ===")
    
    # Test different sizes around a known text area
    base_x, base_y = 200, 300  # Center point
    
    sizes = [
        (50, 25),   # Very small
        (100, 50),  # Small  
        (200, 50),  # Medium width
        (300, 100), # Large
        (400, 150), # Very large
    ]
    
    for i, (width, height) in enumerate(sizes):
        x1 = max(0, base_x - width//2)
        y1 = max(0, base_y - height//2)
        x2 = min(w, base_x + width//2)
        y2 = min(h, base_y + height//2)
        
        bbox = [x1, y1, x2, y2]
        print(f"\nTesting size {width}x{height}: {bbox}")
        
        result = ocr.scan_single_bbox(image_path, bbox)
        texts = result.get('texts', [])
        print(f"Result: {texts}")
        
        # Save crop for inspection
        cropped = image[y1:y2, x1:x2]
        crop_path = f"C:/WorkSpace/OCRio/data/test/size_test_{i}_{width}x{height}.jpg"
        cv2.imwrite(crop_path, cropped)

def diagnose_processing_pipeline():
    """Kiểm tra từng bước trong pipeline OCR"""
    
    ocr = PaddleOCR()
    image_path = r"C:\WorkSpace\OCRio\data\test\01HM00013944_img_1_f6b82855.png"
    
    # Test bbox
    test_bbox = [301, 58, 398, 83]  # Known area with text
    
    print(f"\n=== PIPELINE DIAGNOSIS ===")
    print(f"Testing bbox: {test_bbox}")
    
    # Load image
    image = cv2.imread(image_path)
    x1, y1, x2, y2 = test_bbox
    cropped_region = image[y1:y2, x1:x2]
    
    print(f"Cropped region shape: {cropped_region.shape}")
    
    # Save cropped region
    crop_path = "C:/WorkSpace/OCRio/data/test/pipeline_test_crop.jpg"
    cv2.imwrite(crop_path, cropped_region)
    print(f"Saved crop to: {crop_path}")
    
    # Test each step of the pipeline
    print(f"\n1. Testing detection only...")
    try:
        detect_result = ocr.detect_only(cropped_region)
        print(f"Detection result: {detect_result}")
    except Exception as e:
        print(f"Detection error: {e}")
    
    print(f"\n2. Testing full pipeline...")
    try:
        pipeline_result = ocr.process_pipeline(cropped_region, steps=['detect', 'classify', 'recognize'])
        print(f"Pipeline result: {pipeline_result}")
    except Exception as e:
        print(f"Pipeline error: {e}")
    
    print(f"\n3. Testing extract_text_with_coordinates...")
    try:
        coord_result = ocr.extract_text_with_coordinates(cropped_region)
        print(f"Coordinate result: {coord_result}")
    except Exception as e:
        print(f"Coordinate error: {e}")
    
    print(f"\n4. Testing extract_text_with_confidence_v2...")
    try:
        conf_result = ocr.extract_text_with_confidence_v2(cropped_region)
        print(f"Confidence result: {conf_result}")
    except Exception as e:
        print(f"Confidence error: {e}")

if __name__ == "__main__":
    print("Starting OCR Debug Analysis...")
    print("="*60)
    
    try:
        debug_bbox_issue()
        test_different_bbox_sizes()
        diagnose_processing_pipeline()
        
        print(f"\n" + "="*60)
        print("Debug analysis completed!")
        print("Check the saved crop images in C:/WorkSpace/OCRio/data/test/")
        
    except Exception as e:
        print(f"Error during debug: {e}")
        import traceback
        traceback.print_exc()
