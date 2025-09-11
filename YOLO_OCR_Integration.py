"""
Utility functions để kết hợp YOLO Detection và OCR
"""

import cv2
import numpy as np
from pathlib import Path
import json

def integrate_yolo_ocr(image_path, yolo_detector, ocr_processor, save_visualization=True):
    """
    Tích hợp YOLO detection và OCR recognition
    Args:
        image_path: Đường dẫn ảnh
        yolo_detector: YOLODetector instance
        ocr_processor: PaddleOCR instance
        save_visualization: Có lưu ảnh visualization không
    Returns:
        dict: Kết quả tích hợp
    """
    try:
        # Step 1: YOLO Detection
        print("Step 1: Running YOLO detection...")
        yolo_results = yolo_detector.detect(image_path, get_best_only=False, return_images=False)
        
        detections = yolo_results.get('detections', [])
        print(f"YOLO found {len(detections)} objects")
        
        if not detections:
            return {
                'status': 'no_detections',
                'yolo_results': yolo_results,
                'ocr_results': {},
                'integrated_results': {}
            }
        
        # Step 2: OCR on detected regions
        print("Step 2: Running OCR on detected regions...")
        
        # Prepare labeled bboxes for OCR
        labeled_bboxes = {}
        for i, detection in enumerate(detections):
            class_name = detection['class_name']
            bbox = detection['bbox']
            
            # Use class name as key, but handle duplicates
            key = class_name
            counter = 1
            while key in labeled_bboxes:
                key = f"{class_name}_{counter}"
                counter += 1
            
            labeled_bboxes[key] = bbox
        
        # Run OCR on all detected regions
        ocr_results = ocr_processor.batch_scan_with_bboxes(image_path, labeled_bboxes)
        
        # Step 3: Integrate results
        print("Step 3: Integrating results...")
        integrated_results = {}
        
        for i, detection in enumerate(detections):
            class_name = detection['class_name']
            bbox = detection['bbox']
            yolo_confidence = detection['confidence']
            
            # Find corresponding OCR result
            ocr_key = class_name
            counter = 1
            while ocr_key not in ocr_results and counter <= len(detections):
                ocr_key = f"{class_name}_{counter}"
                counter += 1
            
            if ocr_key in ocr_results:
                ocr_data = ocr_results[ocr_key]
                best_text = ocr_data.get('best_text', '')
                all_texts = ocr_data.get('texts', [])
            else:
                best_text = ''
                all_texts = []
            
            # Handle special cases
            if class_name == 'qr_code':
                best_text = '[QR Code - requires special decoder]'
                ocr_confidence = 0.0
            elif class_name == 'portrait':
                best_text = '[Portrait Photo]'
                ocr_confidence = 0.0
            else:
                # Try to extract confidence from OCR result
                ocr_confidence = 0.0
                if ocr_key in ocr_results:
                    full_result = ocr_results[ocr_key].get('full_result', {})
                    texts = full_result.get('texts', [])
                    if texts and isinstance(texts[0], dict):
                        ocr_confidence = texts[0].get('confidence', 0.0)
                    else:
                        ocr_confidence = 0.8  # Default confidence
            
            integrated_results[f"{class_name}_{i}"] = {
                'class_name': class_name,
                'text': best_text,
                'yolo_confidence': yolo_confidence,
                'ocr_confidence': ocr_confidence,
                'bbox': bbox,
                'all_texts': all_texts,
                'detection_index': i
            }
        
        # Step 4: Create visualization
        visualization_path = None
        if save_visualization:
            visualization_path = create_integrated_visualization(
                image_path, integrated_results
            )
        
        final_result = {
            'status': 'success',
            'image_path': image_path,
            'total_detections': len(detections),
            'yolo_results': yolo_results,
            'ocr_results': ocr_results,
            'integrated_results': integrated_results,
            'visualization_path': visualization_path
        }
        
        return final_result
        
    except Exception as e:
        print(f"Error in integrate_yolo_ocr: {e}")
        return {
            'status': 'error',
            'error': str(e),
            'yolo_results': {},
            'ocr_results': {},
            'integrated_results': {}
        }


def create_integrated_visualization(image_path, integrated_results):
    """
    Tạo ảnh visualization tích hợp YOLO + OCR
    """
    try:
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            return None
        
        vis_image = image.copy()
        
        # Color scheme for different classes
        colors = {
            'name': (0, 255, 0),        # Green
            'id': (255, 0, 0),          # Blue
            'birth': (0, 165, 255),     # Orange
            'sex': (255, 0, 255),       # Magenta
            'nationality': (255, 255, 0), # Cyan
            'place_of_origin': (128, 0, 128), # Purple
            'place_of_residence': (0, 255, 255), # Yellow
            'expiry': (255, 128, 0),    # Light Blue
            'portrait': (128, 128, 128), # Gray
            'qr_code': (0, 0, 255),     # Red
        }
        
        for key, result in integrated_results.items():
            class_name = result['class_name']
            bbox = result['bbox']
            text = result['text']
            yolo_conf = result['yolo_confidence']
            ocr_conf = result['ocr_confidence']
            
            # Get color for this class
            color = colors.get(class_name, (255, 255, 255))  # White default
            
            # Draw bounding box
            cv2.rectangle(vis_image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
            
            # Prepare label
            if text and text not in ['[QR Code - requires special decoder]', '[Portrait Photo]']:
                display_text = text[:30] + "..." if len(text) > 30 else text
                label = f"{class_name}: {display_text}"
            else:
                label = f"{class_name}"
            
            # Add confidence info
            conf_label = f"Y:{yolo_conf:.2f}"
            if ocr_conf > 0:
                conf_label += f" O:{ocr_conf:.2f}"
            
            # Draw label background
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            conf_size = cv2.getTextSize(conf_label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            
            max_width = max(label_size[0], conf_size[0])
            total_height = label_size[1] + conf_size[1] + 15
            
            cv2.rectangle(vis_image, 
                         (bbox[0], bbox[1] - total_height - 5), 
                         (bbox[0] + max_width + 10, bbox[1]), 
                         color, -1)
            
            # Draw text
            cv2.putText(vis_image, label, 
                       (bbox[0] + 5, bbox[1] - conf_size[1] - 8), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            
            cv2.putText(vis_image, conf_label, 
                       (bbox[0] + 5, bbox[1] - 3), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        # Save visualization
        output_dir = Path(image_path).parent
        output_filename = f"{Path(image_path).stem}_yolo_ocr_integrated.jpg"
        output_path = output_dir / output_filename
        
        cv2.imwrite(str(output_path), vis_image)
        print(f"Integrated visualization saved to: {output_path}")
        
        return str(output_path)
        
    except Exception as e:
        print(f"Error creating visualization: {e}")
        return None


def save_integrated_results(results, output_path):
    """
    Lưu kết quả tích hợp ra file JSON
    """
    try:
        # Remove non-serializable items
        clean_results = {}
        for key, value in results.items():
            if key == 'yolo_results':
                # Keep only essential YOLO data
                clean_results[key] = {
                    'detections': value.get('detections', []),
                    'total_detections': value.get('total_detections', 0),
                    'unique_classes': value.get('unique_classes', [])
                }
            elif key == 'ocr_results':
                # Clean OCR results
                clean_ocr = {}
                for ocr_key, ocr_data in value.items():
                    clean_ocr[ocr_key] = {
                        'bbox': ocr_data.get('bbox', []),
                        'texts': ocr_data.get('texts', []),
                        'best_text': ocr_data.get('best_text', '')
                    }
                clean_results[key] = clean_ocr
            else:
                clean_results[key] = value
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(clean_results, f, ensure_ascii=False, indent=2)
        
        print(f"Results saved to: {output_path}")
        
    except Exception as e:
        print(f"Error saving results: {e}")


def extract_document_fields(integrated_results):
    """
    Trích xuất thông tin các trường chính của tài liệu
    """
    fields = {}
    
    for key, result in integrated_results.items():
        class_name = result['class_name']
        text = result['text']
        confidence = result['ocr_confidence']
        
        # Skip non-text fields
        if class_name in ['portrait', 'qr_code']:
            continue
        
        # Clean and validate text
        if text and text.strip() and confidence > 0.3:
            clean_text = text.strip()
            
            # Store the best result for each field type
            if class_name not in fields or confidence > fields[class_name]['confidence']:
                fields[class_name] = {
                    'text': clean_text,
                    'confidence': confidence,
                    'bbox': result['bbox']
                }
    
    return fields


def analyze_detection_quality(integrated_results):
    """
    Phân tích chất lượng detection và OCR
    """
    analysis = {
        'total_detections': len(integrated_results),
        'successful_ocr': 0,
        'failed_ocr': 0,
        'high_confidence_yolo': 0,
        'high_confidence_ocr': 0,
        'class_distribution': {},
        'quality_score': 0.0
    }
    
    for result in integrated_results.values():
        class_name = result['class_name']
        yolo_conf = result['yolo_confidence']
        ocr_conf = result['ocr_confidence']
        text = result['text']
        
        # Count by class
        analysis['class_distribution'][class_name] = analysis['class_distribution'].get(class_name, 0) + 1
        
        # Count high confidence detections
        if yolo_conf > 0.7:
            analysis['high_confidence_yolo'] += 1
        
        if ocr_conf > 0.7:
            analysis['high_confidence_ocr'] += 1
        
        # Count successful OCR
        if text and text.strip() and text not in ['[QR Code - requires special decoder]', '[Portrait Photo]']:
            analysis['successful_ocr'] += 1
        else:
            analysis['failed_ocr'] += 1
    
    # Calculate quality score
    if analysis['total_detections'] > 0:
        yolo_quality = analysis['high_confidence_yolo'] / analysis['total_detections']
        ocr_quality = analysis['successful_ocr'] / analysis['total_detections']
        analysis['quality_score'] = (yolo_quality + ocr_quality) / 2
    
    return analysis


# Example usage function
def demo_integration():
    """Demo function để test tích hợp YOLO + OCR"""
    from devhub.plugins.service_model_detect.YOLODetector import YOLODetector
    from Test2 import PaddleOCR
    
    # Initialize models
    print("Initializing models...")
    yolo = YOLODetector(
        model_path=r"C:\WorkSpace\OCRio\data\share\models\pt\ocr\OCR_QR_CCCD.pt",
        conf_threshold=0.3
    )
    ocr = PaddleOCR()
    
    # Test image
    image_path = r"C:\WorkSpace\OCRio\data\test\01HM00013944_img_1_f6b82855.png"
    
    # Run integration
    print("Running YOLO + OCR integration...")
    results = integrate_yolo_ocr(image_path, yolo, ocr, save_visualization=True)
    
    # Print results
    print(f"\nIntegration Status: {results['status']}")
    
    if results['status'] == 'success':
        print(f"Total detections: {results['total_detections']}")
        
        # Show extracted fields
        fields = extract_document_fields(results['integrated_results'])
        print("\nExtracted document fields:")
        for field_name, field_data in fields.items():
            print(f"  {field_name.upper()}: '{field_data['text']}' (conf: {field_data['confidence']:.3f})")
        
        # Show quality analysis
        quality = analyze_detection_quality(results['integrated_results'])
        print(f"\nQuality Analysis:")
        print(f"  Overall Quality Score: {quality['quality_score']:.3f}")
        print(f"  Successful OCR: {quality['successful_ocr']}/{quality['total_detections']}")
        print(f"  High Confidence YOLO: {quality['high_confidence_yolo']}")
        print(f"  High Confidence OCR: {quality['high_confidence_ocr']}")
        
        # Save results
        output_path = r"C:\WorkSpace\OCRio\data\test\integrated_results.json"
        save_integrated_results(results, output_path)
    
    return results


if __name__ == "__main__":
    demo_integration()
