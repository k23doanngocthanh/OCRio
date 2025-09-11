from config import PtConfig
from YOLODetector import YOLODetector
import os
import cv2

CardSide = ['front', 'back', 'unknown'] 
class CardType:
    CANCUOC_FRONT = 'cccd_new_front'
    CANCUOC_BACK = 'cccd_new_back'
    CCCD_QR_FRONT = 'cccd_qr_front'
    CCCD_QR_BACK = 'cccd_qr_back'
    GPLX_FRONT = 'gplx_front'
    GPLX_BACK = 'gplx_back'

class IDCard01:
    def __init__(self):
        self.id="cmnd_9_so"
        self.card_name = "Chứng minh nhân dân 9 số"
class IDCard02:
    def __init__(self):
        self.id="cmnd_12_so"
        self.card_name = "Chứng minh nhân dân 12 số"
class IDCard03:
    def __init__(self):
        self.id="cccd_barcode"
        self.card_name = "Căn cước công dân mã vạch"
class IDCard04:
    def __init__(self):
        self.id="cccd_chip"
        self.card_name = "Căn cước công dân gắn chip"
class IDCard05:
    def __init__(self):
        self.id="cancuoc"
        self.card_name = "Thẻ căn cước"
        self.card_types = [
            CardType.CANCUOC_FRONT,
            CardType.CANCUOC_BACK,
        ]
        self.template_images = {
            CardType.CANCUOC_FRONT: r"C:\WorkSpace\OCRio\data\share\templates\cccd_new_front_template.jpg",
            CardType.CANCUOC_BACK: r"C:\WorkSpace\OCRio\data\share\templates\cccd_new_back_template.jpg",
        }

        
    
    
class CitizendsCardDetection:
    
    def detect(self, image):
        pt_config = PtConfig()
        model_path = os.path.join(r"C:\WorkSpace\OCRio\data\share\models\pt", "CCCD_FACE_DETECT_2025_NEW_TITLE.pt")
        yolo = YOLODetector(model_path,conf_threshold=0.2, iou_threshold=0.2)
        detections = yolo.detect(image)
          
        print("Detections:", detections)
        rdetections = detections["detections"]
        
        if len(rdetections) == 0:
            return {"message": "No card regions detected.", "detections": []}
        
        # Filter out title detections
        non_title_detections = [det for det in rdetections if det['class_name'] != 'title']
        
        # Merge overlapping bboxes (excluding title)
        merged_detections = self._merge_overlapping_bboxes(non_title_detections)
        
        # Add back title detections without merging
        title_detections = [det for det in rdetections if det['class_name'] == 'title']
        final_detections = merged_detections + title_detections
        
        # Calculate overlap between the two card detections (excluding title)
        card_detections = [det for det in final_detections if det['class_name'] != 'title']
        title_detections = [det for det in final_detections if det['class_name'] == 'title']
        
        if len(card_detections) >= 2:
            # Check if the two card detections overlap significantly
            bbox1 = card_detections[0]['bbox']
            bbox2 = card_detections[1]['bbox']
            overlap = self._calculate_overlap(bbox1, bbox2)
            
            print(f"Overlap between {card_detections[0]['class_name']} and {card_detections[1]['class_name']}: {overlap:.3f}")
            
            # If overlap is significant, keep only the one with higher confidence
            if overlap > 0.3:  # 30% overlap threshold
                if card_detections[0]['confidence'] > card_detections[1]['confidence']:
                    final_detections = [card_detections[0]] + title_detections
                    print(f"Merged: Keeping {card_detections[0]['class_name']} (confidence: {card_detections[0]['confidence']:.3f})")
                else:
                    final_detections = [card_detections[1]] + title_detections
                    print(f"Merged: Keeping {card_detections[1]['class_name']} (confidence: {card_detections[1]['confidence']:.3f})")
            
        for det in final_detections:
            print(f"=============Class: {det}")
        
        return {"detections": final_detections}
        
    def _merge_overlapping_bboxes(self, detections, overlap_threshold=0.5):
            if not detections:
                return []
            
            # Sort by confidence score (highest first)
            sorted_detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
            merged = []
            
            for current in sorted_detections:
                should_merge = False
                
                for i, existing in enumerate(merged):
                    if self._calculate_overlap(current['bbox'], existing['bbox']) > overlap_threshold:
                        # Merge bboxes - keep the one with higher confidence as primary
                        if current['confidence'] > existing['confidence']:
                            merged[i] = current
                            should_merge = True
                            break
                
                if not should_merge:
                    merged.append(current)
            
            return merged
        
    def _calculate_overlap(self, bbox1, bbox2):
        # bbox format: [x1, y1, x2, y2]
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # Calculate intersection
        x1_intersect = max(x1_1, x1_2)
        y1_intersect = max(y1_1, y1_2)
        x2_intersect = min(x2_1, x2_2)
        y2_intersect = min(y2_1, y2_2)
        
        if x2_intersect <= x1_intersect or y2_intersect <= y1_intersect:
            return 0.0
        
        intersection_area = (x2_intersect - x1_intersect) * (y2_intersect - y1_intersect)
        
        # Calculate union
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union_area = area1 + area2 - intersection_area
        
        return intersection_area / union_area if union_area > 0 else 0.0
       

if __name__ == "__main__":
    detector = CitizendsCardDetection()
    test_image_path = r"C:\WorkSpace\OCRio\data\test\01HM00014584_img_1_429636ac.png"
    image = cv2.imread(test_image_path)
    
    if image is None:
        print(f"Error: Could not load image from {test_image_path}")
        exit(1)
    
    result = detector.detect(image)
    
    # Draw bounding boxes and show image
    if result and "detections" in result:
        for detection in result["detections"]:
            bbox = detection["bbox"]
            class_name = detection["class_name"]
            confidence = detection["confidence"]
            
            # Draw rectangle
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            label = f"{class_name}: {confidence:.2f}"
            cv2.putText(image, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
# Save image with detections
output_path = r"C:\WorkSpace\OCRio\data\test\detection_result.jpg"
cv2.imwrite(output_path, image)
print(f"Detection result saved to: {output_path}")
print(result)