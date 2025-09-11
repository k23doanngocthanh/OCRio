"""
Tool để so sánh và mapping bbox giữa YOLO và PaddleOCR
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from Test2 import PaddleOCR

def calculate_bbox_overlap(bbox1, bbox2):
    """
    Tính toán IoU (Intersection over Union) giữa 2 bbox
    Args:
        bbox1, bbox2: [x1, y1, x2, y2]
    Returns:
        float: IoU score (0-1)
    """
    x1_1, y1_1, x2_1, y2_1 = bbox1
    x1_2, y1_2, x2_2, y2_2 = bbox2
    
    # Tính intersection
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i <= x1_i or y2_i <= y1_i:
        return 0.0
    
    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    
    # Tính union
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0

def calculate_bbox_distance(bbox1, bbox2):
    """
    Tính khoảng cách giữa tâm của 2 bbox
    """
    cx1 = (bbox1[0] + bbox1[2]) / 2
    cy1 = (bbox1[1] + bbox1[3]) / 2
    cx2 = (bbox2[0] + bbox2[2]) / 2
    cy2 = (bbox2[1] + bbox2[3]) / 2
    
    return np.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)

def convert_polygon_to_bbox(polygon):
    """
    Convert polygon (4 points) to bbox [x1, y1, x2, y2]
    Args:
        polygon: List of 4 points [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
    Returns:
        list: [x1, y1, x2, y2]
    """
    if isinstance(polygon, list) and len(polygon) >= 4:
        x_coords = [point[0] for point in polygon]
        y_coords = [point[1] for point in polygon]
        return [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]
    return polygon

def compare_yolo_paddle_bboxes(image_path, yolo_detector=None, show_visualization=True):
    """
    So sánh bbox giữa YOLO và PaddleOCR detection
    Args:
        image_path: Đường dẫn ảnh
        yolo_detector: YOLODetector instance (optional)
        show_visualization: Hiển thị visualization
    Returns:
        dict: Kết quả so sánh
    """
    # Initialize OCR
    ocr = PaddleOCR()
    
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Cannot load image: {image_path}")
    
    h, w = image.shape[:2]
    print(f"Image dimensions: {w}x{h}")
    
    # Get PaddleOCR detections
    print("Running PaddleOCR detection...")
    paddle_result = ocr.detect_only(image_path)
    paddle_regions = paddle_result.get('text_regions', [])
    
    # Convert PaddleOCR polygons to bboxes
    paddle_bboxes = []
    for region in paddle_regions:
        bbox = convert_polygon_to_bbox(region)
        paddle_bboxes.append(bbox)
    
    print(f"PaddleOCR found {len(paddle_bboxes)} text regions")
    
    # Get YOLO detections (if detector provided)
    yolo_bboxes = []
    yolo_detections = []
    
    if yolo_detector:
        print("Running YOLO detection...")
        yolo_result = yolo_detector.detect(image_path, get_best_only=False)
        yolo_detections = yolo_result.get('detections', [])
        yolo_bboxes = [det['bbox'] for det in yolo_detections]
        print(f"YOLO found {len(yolo_bboxes)} objects")
    else:
        # Use sample YOLO bboxes for testing
        print("Using sample YOLO bboxes (no detector provided)")
        yolo_bboxes = [
            [301, 58, 398, 83],    # name
            [301, 130, 450, 155],  # id  
            [301, 202, 550, 227],  # birth
            [301, 274, 400, 299],  # sex
            [301, 346, 450, 371],  # nationality
            [301, 418, 650, 443],  # place_of_origin
            [301, 490, 750, 540],  # place_of_residence
        ]
        yolo_detections = [{'bbox': bbox, 'class_name': f'field_{i}', 'confidence': 0.9} 
                          for i, bbox in enumerate(yolo_bboxes)]
    
    # Compare bboxes
    print(f"\\nComparing {len(yolo_bboxes)} YOLO bboxes with {len(paddle_bboxes)} PaddleOCR bboxes...")
    
    comparison_results = []
    matches = []
    
    for i, yolo_bbox in enumerate(yolo_bboxes):
        best_match = None
        best_iou = 0.0
        best_distance = float('inf')
        best_paddle_idx = -1
        
        for j, paddle_bbox in enumerate(paddle_bboxes):
            iou = calculate_bbox_overlap(yolo_bbox, paddle_bbox)
            distance = calculate_bbox_distance(yolo_bbox, paddle_bbox)
            
            if iou > best_iou or (iou == best_iou and distance < best_distance):
                best_iou = iou
                best_distance = distance
                best_match = paddle_bbox
                best_paddle_idx = j
        
        # Calculate offset between YOLO and PaddleOCR
        if best_match:
            offset_x = (yolo_bbox[0] + yolo_bbox[2])/2 - (best_match[0] + best_match[2])/2
            offset_y = (yolo_bbox[1] + yolo_bbox[3])/2 - (best_match[1] + best_match[3])/2
            
            size_diff_w = (yolo_bbox[2] - yolo_bbox[0]) - (best_match[2] - best_match[0])
            size_diff_h = (yolo_bbox[3] - yolo_bbox[1]) - (best_match[3] - best_match[1])
        else:
            offset_x = offset_y = size_diff_w = size_diff_h = 0
        
        result = {
            'yolo_bbox': yolo_bbox,
            'yolo_class': yolo_detections[i].get('class_name', f'unknown_{i}'),
            'yolo_confidence': yolo_detections[i].get('confidence', 0.0),
            'paddle_bbox': best_match,
            'paddle_index': best_paddle_idx,
            'iou': best_iou,
            'distance': best_distance,
            'offset_x': offset_x,
            'offset_y': offset_y,
            'size_diff_w': size_diff_w,
            'size_diff_h': size_diff_h,
            'has_match': best_iou > 0.1  # Threshold for considering a match
        }
        
        comparison_results.append(result)
        
        if best_iou > 0.1:
            matches.append(result)
    
    # Print comparison statistics
    print(f"\\n=== COMPARISON RESULTS ===")
    print(f"Total YOLO detections: {len(yolo_bboxes)}")
    print(f"Total PaddleOCR detections: {len(paddle_bboxes)}")
    print(f"Matches found (IoU > 0.1): {len(matches)}")
    print(f"Match rate: {len(matches)/len(yolo_bboxes)*100:.1f}%")
    
    if matches:
        avg_iou = np.mean([m['iou'] for m in matches])
        avg_distance = np.mean([m['distance'] for m in matches])
        avg_offset_x = np.mean([m['offset_x'] for m in matches])
        avg_offset_y = np.mean([m['offset_y'] for m in matches])
        avg_size_diff_w = np.mean([m['size_diff_w'] for m in matches])
        avg_size_diff_h = np.mean([m['size_diff_h'] for m in matches])
        
        print(f"\\nAverage metrics for matches:")
        print(f"  IoU: {avg_iou:.3f}")
        print(f"  Distance: {avg_distance:.1f} pixels")
        print(f"  Offset X: {avg_offset_x:.1f} pixels")
        print(f"  Offset Y: {avg_offset_y:.1f} pixels")
        print(f"  Size diff W: {avg_size_diff_w:.1f} pixels")
        print(f"  Size diff H: {avg_size_diff_h:.1f} pixels")
    
    # Detailed comparison
    print(f"\\n=== DETAILED COMPARISON ===")
    for i, result in enumerate(comparison_results):
        print(f"\\nYOLO {i+1} ({result['yolo_class']}):")
        print(f"  YOLO bbox: {result['yolo_bbox']}")
        if result['has_match']:
            print(f"  Paddle bbox: {result['paddle_bbox']}")
            print(f"  IoU: {result['iou']:.3f}")
            print(f"  Distance: {result['distance']:.1f}px")
            print(f"  Offset: ({result['offset_x']:.1f}, {result['offset_y']:.1f})px")
            print(f"  Size diff: ({result['size_diff_w']:.1f}, {result['size_diff_h']:.1f})px")
        else:
            print(f"  No matching PaddleOCR detection found")
    
    # Create visualization
    if show_visualization:
        create_bbox_comparison_visualization(image, comparison_results, image_path)
    
    return {
        'comparison_results': comparison_results,
        'matches': matches,
        'yolo_bboxes': yolo_bboxes,
        'paddle_bboxes': paddle_bboxes,
        'statistics': {
            'total_yolo': len(yolo_bboxes),
            'total_paddle': len(paddle_bboxes),
            'matches_found': len(matches),
            'match_rate': len(matches)/len(yolo_bboxes) if yolo_bboxes else 0,
            'avg_iou': np.mean([m['iou'] for m in matches]) if matches else 0,
            'avg_distance': np.mean([m['distance'] for m in matches]) if matches else 0,
            'avg_offset_x': np.mean([m['offset_x'] for m in matches]) if matches else 0,
            'avg_offset_y': np.mean([m['offset_y'] for m in matches]) if matches else 0,
        }
    }

def create_bbox_comparison_visualization(image, comparison_results, image_path):
    """
    Tạo visualization so sánh bbox YOLO vs PaddleOCR
    """
    try:
        vis_image = image.copy()
        
        for i, result in enumerate(comparison_results):
            yolo_bbox = result['yolo_bbox']
            paddle_bbox = result['paddle_bbox']
            class_name = result['yolo_class']
            iou = result['iou']
            
            # Draw YOLO bbox in blue
            cv2.rectangle(vis_image, (yolo_bbox[0], yolo_bbox[1]), 
                         (yolo_bbox[2], yolo_bbox[3]), (255, 0, 0), 2)
            
            # Draw class name
            cv2.putText(vis_image, f"Y:{class_name}", 
                       (yolo_bbox[0], yolo_bbox[1]-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            
            # Draw PaddleOCR bbox in green (if match found)
            if result['has_match'] and paddle_bbox:
                cv2.rectangle(vis_image, (paddle_bbox[0], paddle_bbox[1]), 
                             (paddle_bbox[2], paddle_bbox[3]), (0, 255, 0), 2)
                
                # Draw IoU score
                cv2.putText(vis_image, f"P:IoU{iou:.2f}", 
                           (paddle_bbox[0], paddle_bbox[3]+15), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                
                # Draw line connecting centers
                yolo_center = ((yolo_bbox[0] + yolo_bbox[2])//2, (yolo_bbox[1] + yolo_bbox[3])//2)
                paddle_center = ((paddle_bbox[0] + paddle_bbox[2])//2, (paddle_bbox[1] + paddle_bbox[3])//2)
                cv2.line(vis_image, yolo_center, paddle_center, (0, 255, 255), 1)
        
        # Add legend
        cv2.putText(vis_image, "Blue: YOLO, Green: PaddleOCR", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Save visualization
        output_path = image_path.replace('.', '_bbox_comparison.')
        cv2.imwrite(output_path, vis_image)
        print(f"\\nVisualization saved to: {output_path}")
        
    except Exception as e:
        print(f"Error creating visualization: {e}")

def suggest_bbox_adjustment(comparison_results):
    """
    Đề xuất cách điều chỉnh bbox để mapping tốt hơn
    """
    if not comparison_results:
        return None
    
    matches = [r for r in comparison_results if r['has_match']]
    
    if not matches:
        print("No matches found to suggest adjustments")
        return None
    
    # Calculate average adjustments needed
    avg_offset_x = np.mean([m['offset_x'] for m in matches])
    avg_offset_y = np.mean([m['offset_y'] for m in matches])
    avg_size_diff_w = np.mean([m['size_diff_w'] for m in matches])
    avg_size_diff_h = np.mean([m['size_diff_h'] for m in matches])
    
    print(f"\\n=== BBOX ADJUSTMENT SUGGESTIONS ===")
    print(f"Based on {len(matches)} matches:")
    print(f"  Average X offset: {avg_offset_x:.1f}px")
    print(f"  Average Y offset: {avg_offset_y:.1f}px")
    print(f"  Average width difference: {avg_size_diff_w:.1f}px")
    print(f"  Average height difference: {avg_size_diff_h:.1f}px")
    
    # Generate adjustment function
    def adjust_yolo_bbox_to_paddle(yolo_bbox):
        """
        Adjust YOLO bbox to better match PaddleOCR detection
        """
        x1, y1, x2, y2 = yolo_bbox
        
        # Apply average offsets
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        w = x2 - x1
        h = y2 - y1
        
        # Adjust center position
        new_cx = cx - avg_offset_x
        new_cy = cy - avg_offset_y
        
        # Adjust size
        new_w = w - avg_size_diff_w
        new_h = h - avg_size_diff_h
        
        # Convert back to bbox
        new_x1 = int(new_cx - new_w/2)
        new_y1 = int(new_cy - new_h/2)
        new_x2 = int(new_cx + new_w/2)
        new_y2 = int(new_cy + new_h/2)
        
        return [new_x1, new_y1, new_x2, new_y2]
    
    print(f"\\nSuggested adjustment function:")
    print(f"def adjust_yolo_bbox_to_paddle(yolo_bbox):")
    print(f"    x1, y1, x2, y2 = yolo_bbox")
    print(f"    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2")
    print(f"    w, h = x2 - x1, y2 - y1")
    print(f"    new_cx = cx - {avg_offset_x:.1f}")
    print(f"    new_cy = cy - {avg_offset_y:.1f}")
    print(f"    new_w = w - {avg_size_diff_w:.1f}")
    print(f"    new_h = h - {avg_size_diff_h:.1f}")
    print(f"    return [int(new_cx - new_w/2), int(new_cy - new_h/2), ")
    print(f"            int(new_cx + new_w/2), int(new_cy + new_h/2)]")
    
    return {
        'avg_offset_x': avg_offset_x,
        'avg_offset_y': avg_offset_y,
        'avg_size_diff_w': avg_size_diff_w,
        'avg_size_diff_h': avg_size_diff_h,
        'adjustment_function': adjust_yolo_bbox_to_paddle
    }

def test_bbox_mapping():
    """Test function để demo so sánh bbox"""
    
    # Test image
    image_path = r"C:\\WorkSpace\\OCRio\\data\\test\\01HM00013944_img_1_f6b82855.png"
    
    print("Testing YOLO vs PaddleOCR bbox mapping...")
    print("="*60)
    
    # Option 1: Test with actual YOLO detector
    try:
        # Import YOLO detector if available
        import sys
        sys.path.append('C:/WorkSpace/OCRio')
        from devhub.plugins.service_model_detect.YOLODetector import YOLODetector
        
        yolo = YOLODetector(
            model_path=r"C:\\WorkSpace\\OCRio\\data\\share\\models\\pt\\ocr\\OCR_QR_CCCD.pt",
            conf_threshold=0.3
        )
        
        print("Using actual YOLO detector...")
        results = compare_yolo_paddle_bboxes(image_path, yolo_detector=yolo)
        
    except Exception as e:
        print(f"Cannot load YOLO detector: {e}")
        print("Using sample YOLO bboxes...")
        results = compare_yolo_paddle_bboxes(image_path, yolo_detector=None)
    
    # Analyze results and suggest adjustments
    suggestions = suggest_bbox_adjustment(results['comparison_results'])
    
    return results, suggestions

if __name__ == "__main__":
    test_bbox_mapping()
