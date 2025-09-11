"""
Demo script để test OCR với bbox đã cho
"""

import cv2
import numpy as np
from Test2 import PaddleOCR

def demo_bbox_ocr():
    """Demo cách sử dụng OCR với bbox"""
    
    # Initialize OCR
    print("Initializing PaddleOCR...")
    ocr = PaddleOCR()
    
    # Test image path
    image_path = r"C:\WorkSpace\OCRio\data\test\01HM00013944_img_1_f6b82855.png"
    
    # Load image to get dimensions
    image = cv2.imread(image_path)
    if image is None:
        print(f"Cannot load image: {image_path}")
        return
    
    h, w = image.shape[:2]
    print(f"Image dimensions: {w}x{h}")
    
    # Example: Simulate YOLO detection results
    # These would normally come from your YOLODetector
    yolo_detections = [
        {
            'class_name': 'name',
            'bbox': [301, 58, 398, 83],
            'confidence': 0.95
        },
        {
            'class_name': 'id',
            'bbox': [500, 150, 800, 190],
            'confidence': 0.92
        },
        {
            'class_name': 'place_of_residence',
            'bbox': [100, 250, 600, 320],
            'confidence': 0.88
        },
        {
            'class_name': 'qr_code',
            'bbox': [50, 400, 200, 550],
            'confidence': 0.85
        }
    ]
    
    print(f"\nProcessing {len(yolo_detections)} detected regions...")
    
    # Method 1: Scan each bbox individually
    print("\n" + "="*60)
    print("METHOD 1: Individual bbox scanning")
    print("="*60)
    
    for i, detection in enumerate(yolo_detections):
        class_name = detection['class_name']
        bbox = detection['bbox']
        confidence = detection['confidence']
        
        print(f"\n{i+1}. Scanning {class_name} (confidence: {confidence:.3f})")
        print(f"   BBox: {bbox}")
        
        # Scan single bbox
        result = ocr.scan_single_bbox(image_path, bbox)
        
        print(f"   OCR Results:")
        if result.get('error'):
            print(f"     Error: {result['error']}")
        else:
            texts = result.get('texts', [])
            if not texts:
                print(f"     No text found")
            else:
                for j, text_result in enumerate(texts):
                    if isinstance(text_result, dict):
                        text = text_result.get('text', '')
                        conf = text_result.get('confidence', 0)
                        print(f"     Text {j+1}: '{text}' (conf: {conf:.3f})")
                    else:
                        print(f"     Text {j+1}: '{text_result}'")
    
    # Method 2: Batch scan all bboxes
    print("\n" + "="*60)
    print("METHOD 2: Batch bbox scanning")
    print("="*60)
    
    # Extract just the bboxes
    bbox_list = [det['bbox'] for det in yolo_detections]
    
    batch_results = ocr.scan_image_with_bbox(image_path, bbox_list, return_coordinates=True)
    
    for result in batch_results:
        region_idx = result['region_index']
        bbox = result['region_bbox']
        class_name = yolo_detections[region_idx]['class_name']
        
        print(f"\nRegion {region_idx + 1} ({class_name}): {bbox}")
        
        texts = result.get('texts', [])
        if not texts:
            print("  No text found")
        else:
            for j, text_result in enumerate(texts):
                if isinstance(text_result, dict):
                    text = text_result.get('text', '')
                    conf = text_result.get('confidence', 0)
                    orig_bbox = text_result.get('bbox', [])
                    print(f"  Text {j+1}: '{text}' (conf: {conf:.3f}) at {orig_bbox}")
                else:
                    print(f"  Text {j+1}: '{text_result}'")
    
    # Method 3: Labeled bbox scanning
    print("\n" + "="*60)
    print("METHOD 3: Labeled bbox scanning")
    print("="*60)
    
    # Create labeled bboxes dictionary
    labeled_bboxes = {}
    for detection in yolo_detections:
        labeled_bboxes[detection['class_name']] = detection['bbox']
    
    labeled_results = ocr.batch_scan_with_bboxes(image_path, labeled_bboxes)
    
    print("\nFinal extracted information:")
    for label, result in labeled_results.items():
        best_text = result['best_text']
        all_texts = result['texts']
        bbox = result['bbox']
        
        print(f"  {label.upper()}: '{best_text}'")
        if len(all_texts) > 1:
            print(f"    (Other texts found: {all_texts[1:]})")
        print(f"    BBox: {bbox}")
    
    # Method 4: Integration with YOLO-style workflow
    print("\n" + "="*60)
    print("METHOD 4: YOLO + OCR Integration")
    print("="*60)
    
    def yolo_ocr_pipeline(image_path, yolo_detections, ocr_processor):
        """
        Complete pipeline: YOLO detection -> OCR recognition
        """
        results = {}
        
        for detection in yolo_detections:
            class_name = detection['class_name']
            bbox = detection['bbox']
            yolo_confidence = detection['confidence']
            
            # Skip QR codes (they need different processing)
            if class_name == 'qr_code':
                results[class_name] = {
                    'text': '[QR Code - requires special decoder]',
                    'yolo_confidence': yolo_confidence,
                    'ocr_confidence': 0.0,
                    'bbox': bbox
                }
                continue
            
            # Run OCR on the detected region
            ocr_result = ocr_processor.scan_single_bbox(image_path, bbox)
            
            # Get best text
            texts = ocr_result.get('texts', [])
            if texts:
                if isinstance(texts[0], dict):
                    best_text = texts[0].get('text', '')
                    ocr_confidence = texts[0].get('confidence', 0.0)
                else:
                    best_text = str(texts[0])
                    ocr_confidence = 0.8  # Default confidence
            else:
                best_text = ''
                ocr_confidence = 0.0
            
            results[class_name] = {
                'text': best_text,
                'yolo_confidence': yolo_confidence,
                'ocr_confidence': ocr_confidence,
                'bbox': bbox,
                'all_texts': texts
            }
        
        return results
    
    # Run the integrated pipeline
    final_results = yolo_ocr_pipeline(image_path, yolo_detections, ocr)
    
    print("\nIntegrated YOLO + OCR Results:")
    print("-" * 40)
    for field, data in final_results.items():
        text = data['text']
        yolo_conf = data['yolo_confidence']
        ocr_conf = data['ocr_confidence']
        bbox = data['bbox']
        
        print(f"{field.upper()}: '{text}'")
        print(f"  YOLO Confidence: {yolo_conf:.3f}")
        print(f"  OCR Confidence: {ocr_conf:.3f}")
        print(f"  BBox: {bbox}")
        print()
    
    # Save visualization
    print("Creating visualization...")
    vis_image = image.copy()
    
    for field, data in final_results.items():
        bbox = data['bbox']
        text = data['text']
        yolo_conf = data['yolo_confidence']
        
        # Draw bounding box
        cv2.rectangle(vis_image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
        
        # Draw label
        label = f"{field}: {text[:20]}..." if len(text) > 20 else f"{field}: {text}"
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        cv2.rectangle(vis_image, (bbox[0], bbox[1] - label_size[1] - 10), 
                     (bbox[0] + label_size[0], bbox[1]), (0, 255, 0), -1)
        cv2.putText(vis_image, label, (bbox[0], bbox[1] - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    
    # Save visualization
    output_path = r"C:\WorkSpace\OCRio\data\test\yolo_ocr_result.jpg"
    cv2.imwrite(output_path, vis_image)
    print(f"Visualization saved to: {output_path}")
    
    return final_results


def test_with_different_images():
    """Test with multiple images"""
    ocr = PaddleOCR()
    
    test_images = [
        r"C:\WorkSpace\OCRio\data\test\01HM00013944_img_1_f6b82855.png",
        r"C:\WorkSpace\OCRio\data\test\01HM00013263_img_2_a019d23c.png",
        r"C:\WorkSpace\OCRio\data\test\z6997414752657_cb2a835d921a55cf8be9bb503c4511f2.jpg"
    ]
    
    # Example bbox for name field (adjust for each image)
    name_bbox = [100, 50, 400, 100]
    
    for image_path in test_images:
        if cv2.imread(image_path) is not None:
            print(f"\nTesting: {image_path}")
            result = ocr.scan_single_bbox(image_path, name_bbox)
            
            texts = result.get('texts', [])
            if texts:
                print(f"Found text: {texts}")
            else:
                print("No text found")
        else:
            print(f"Cannot load: {image_path}")


if __name__ == "__main__":
    print("Starting BBox OCR Demo...")
    print("="*80)
    
    try:
        # Run main demo
        demo_results = demo_bbox_ocr()
        
        print("\n" + "="*80)
        print("Demo completed successfully!")
        
        # Optional: Test with different images
        print("\nTesting with different images...")
        test_with_different_images()
        
    except Exception as e:
        print(f"Error during demo: {e}")
        import traceback
        traceback.print_exc()
