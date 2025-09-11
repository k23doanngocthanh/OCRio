import cv2
from ultralytics import YOLO
import numpy as np
from collections import defaultdict
from PIL import Image
import io
#from devhub.plugins.service_image_handle.ORBImageAligner import ORBImageAligner
from ORBImageAligner import ORBImageAligner
import traceback
class YOLODetector:
    def __init__(self, model_path=None, conf_threshold=0.5, iou_threshold=0.45):
        """
        Initialize YOLO detector
        Args:
            model_path: Path to YOLO model file
            conf_threshold: Confidence threshold for filtering detections
            iou_threshold: IoU threshold for Non-Maximum Suppression
        """
        print(f"Loading YOLO model from {model_path}")
        print(f"Confidence threshold: {conf_threshold}, IoU threshold: {iou_threshold}")
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        
        # Print model info
        print(f"Model classes: {list(self.model.names.values())}")

    def preprocess_image(self, image):
        """
        Preprocess image for better detection with optimal quality preservation
        Args:
            image: OpenCV image array
        Returns:
            Preprocessed image and original dimensions
        """
        height, width = image.shape[:2]
        original_dims = (width, height)
        
        # Calculate optimal size for YOLO while preserving aspect ratio and quality
        # For OCR tasks, we want to maintain readability
        max_size = 1280  # Increased from 640 for better OCR quality
        min_size = 640   # Minimum size to ensure detectability
        
        # Calculate scale factor
        scale_factor = 1.0
        
        # If image is too large, scale down
        if max(height, width) > max_size:
            scale_factor = max_size / max(height, width)
        # If image is too small, scale up (but be careful not to over-scale)
        elif max(height, width) < min_size:
            scale_factor = min_size / max(height, width)
            # Don't scale up more than 2x to avoid artifacts
            scale_factor = min(scale_factor, 2.0)
        
        # Apply scaling if needed
        if scale_factor != 1.0:
            new_width = int(width * scale_factor)
            new_height = int(height * scale_factor)
            
            # Ensure dimensions are multiples of 32 for YOLO
            new_width = ((new_width + 31) // 32) * 32
            new_height = ((new_height + 31) // 32) * 32
            
            # Use high-quality interpolation
            if scale_factor < 1.0:  # Downscaling
                interpolation = cv2.INTER_AREA  # Best for downscaling
            else:  # Upscaling
                interpolation = cv2.INTER_CUBIC  # Good for upscaling
            
            image = cv2.resize(image, (new_width, new_height), interpolation=interpolation)
            print(f"Resized image from {width}x{height} to {new_width}x{new_height} (scale: {scale_factor:.3f})")
        else:
            # Even if not resizing, ensure dimensions are multiples of 32
            new_width = ((width + 31) // 32) * 32
            new_height = ((height + 31) // 32) * 32
            
            if new_width != width or new_height != height:
                image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LANCZOS4)
                print(f"Adjusted image dimensions from {width}x{height} to {new_width}x{new_height} for YOLO compatibility")
        
        # 2. Enhance image quality for better detection
        enhanced_image = self.enhance_image(image)
        
        return enhanced_image, original_dims

    def enhance_image(self, image):
        """
        Enhance image quality for better detection with multiple techniques
        """
        # 1. Convert to LAB color space for better contrast enhancement
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # 2. Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to L channel
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        l_enhanced = clahe.apply(l)
        
        # 3. Merge channels and convert back to BGR
        enhanced = cv2.merge([l_enhanced, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        
        # 4. Apply bilateral filter to reduce noise while preserving edges
        enhanced = cv2.bilateralFilter(enhanced, 9, 75, 75)
        
        # 5. Sharpen the image slightly for better text detection
        kernel = np.array([[-1,-1,-1], 
                          [-1, 9,-1], 
                          [-1,-1,-1]])
        sharpened = cv2.filter2D(enhanced, -1, kernel)
        
        # 6. Blend original and sharpened (30% sharpening)
        final_image = cv2.addWeighted(enhanced, 0.7, sharpened, 0.3, 0)
        
        return final_image

    def get_optimal_inference_params(self, image_shape):
        """
        Get optimal inference parameters based on image characteristics
        Args:
            image_shape: (height, width) of the image
        Returns:
            Dict with optimal parameters
        """
        height, width = image_shape
        image_size = max(height, width)
        
        # Adjust parameters based on image size and content
        if image_size >= 1280:
            # Large images - use higher image size for inference
            imgsz = 1280
            conf_boost = 0.0  # Don't lower confidence for large images
        elif image_size >= 640:
            # Medium images
            imgsz = 640
            conf_boost = -0.05  # Slightly lower confidence
        else:
            # Small images - might need lower confidence
            imgsz = 640
            conf_boost = -0.1
        
        return {
            'imgsz': imgsz,
            'conf_adjustment': conf_boost,
            'augment': image_size < 800  # Use test-time augmentation for smaller images
        }

    def detect(self, image_path, get_best_only=False, return_images=False, enhance=True, filter_strategy='best_per_location'):
        """
        Detect objects in image with improved accuracy
        
        Args:
            image_path: Path to image or image array
            get_best_only: Whether to filter results
            return_images: Whether to return PIL images for visualization
            enhance: Whether to enhance image before detection
            filter_strategy: Strategy for filtering results:
                - 'best_per_class': Chỉ lấy 1 kết quả tốt nhất cho mỗi class
                - 'best_per_location': Chỉ lấy 1 kết quả tốt nhất cho mỗi vị trí (tránh trùng lặp)
                - 'best_per_class_and_location': Kết hợp cả 2 (recommended)
                - 'none': Không filter
        """
        # Load image
        if isinstance(image_path, str):
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image from path: {image_path}")
        else:
            image = image_path
        
        original_image = image.copy()
        original_height, original_width = image.shape[:2]
        
        # Preprocess image
        if enhance:
            processed_image, original_dims = self.preprocess_image(image)
        else:
            processed_image = image
            original_dims = (original_width, original_height)
        
        # Get optimal inference parameters
        inference_params = self.get_optimal_inference_params(processed_image.shape[:2])
        
        # Adjust confidence threshold
        adjusted_conf = max(0.01, self.conf_threshold + inference_params['conf_adjustment'])
        
        # Run inference with optimal parameters
        results = self.model(
            processed_image, 
            conf=adjusted_conf,
            iou=self.iou_threshold,
            imgsz=inference_params['imgsz'],
            augment=inference_params['augment'],
            verbose=False
        )
        
        print(f"Inference params: imgsz={inference_params['imgsz']}, conf={adjusted_conf:.3f}, augment={inference_params['augment']}")
        
        detected_objects = []
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Extract bounding box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = float(box.conf[0].cpu().numpy())
                    class_id = int(box.cls[0].cpu().numpy())
                    class_name = self.model.names[class_id]
                    
                    # Scale coordinates back to original image size if resized
                    if enhance and (processed_image.shape[:2] != (original_height, original_width)):
                        scale_x = original_width / processed_image.shape[1]
                        scale_y = original_height / processed_image.shape[0]
                        
                        x1 = int(x1 * scale_x)
                        y1 = int(y1 * scale_y)
                        x2 = int(x2 * scale_x)
                        y2 = int(y2 * scale_y)
                    else:
                        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    
                    # Validate bounding box
                    x1 = max(0, x1)
                    y1 = max(0, y1)
                    x2 = min(original_width, x2)
                    y2 = min(original_height, y2)
                    
                    # Skip if box is too small
                    if (x2 - x1) < 10 or (y2 - y1) < 10:
                        continue
                    
                    detected_objects.append({
                        'class_name': class_name,
                        'class_id': class_id,
                        'confidence': confidence,
                        'bbox': [x1, y1, x2, y2],
                        'center': [int((x1 + x2) / 2), int((y1 + y2) / 2)],
                        'width': int(x2 - x1),
                        'height': int(y2 - y1),
                        'area': int((x2 - x1) * (y2 - y1))
                    })
        
        # Apply Non-Maximum Suppression manually if needed
        detected_objects = self.apply_custom_nms(detected_objects)
        
        # Filter to get best results based on strategy
        if get_best_only:
            if filter_strategy == 'best_per_class':
                # Chỉ lấy 1 kết quả tốt nhất cho mỗi class
                best_results_dict = self.get_best_ocr_results(detected_objects)
                detected_objects = [
                    {
                        'class_name': label,
                        'confidence': item['confidence'],
                        'bbox': item['bbox'],
                        'text': item.get('text', ''),
                        'center': [(item['bbox'][0] + item['bbox'][2]) // 2, 
                                  (item['bbox'][1] + item['bbox'][3]) // 2],
                        'width': item['bbox'][2] - item['bbox'][0],
                        'height': item['bbox'][3] - item['bbox'][1],
                        'area': (item['bbox'][2] - item['bbox'][0]) * (item['bbox'][3] - item['bbox'][1])
                    }
                    for label, item in best_results_dict.items()
                ]
            elif filter_strategy == 'best_per_location':
                # Chỉ lấy 1 kết quả tốt nhất cho mỗi vị trí
                detected_objects = self.get_best_results_per_location(detected_objects, min_distance=50)
            elif filter_strategy == 'best_per_class_and_location':
                # Kết hợp: 1 kết quả tốt nhất cho mỗi class tại mỗi vị trí
                detected_objects = self.get_best_results_by_class_and_location(detected_objects, min_distance=50)
            # filter_strategy == 'none' -> không filter
        
        # Sort by confidence (highest first)
        detected_objects.sort(key=lambda x: x['confidence'], reverse=True)
        
        result_dict = {
            'detections': detected_objects,
            'total_detections': len(detected_objects),
            'unique_classes': list(set([obj['class_name'] for obj in detected_objects])),
            'class_counts': self._get_class_counts(detected_objects),
            'image_info': {
                'original_size': f"{original_width}x{original_height}",
                'processed_size': f"{processed_image.shape[1]}x{processed_image.shape[0]}",
                'enhanced': enhance
            }
        }
        
        # Optionally return PIL Images
        if return_images:
            result_dict['images'] = self._create_result_images(original_image, detected_objects)
        
        return result_dict

    def apply_custom_nms(self, detections, iou_threshold=0.5):
        """
        Apply custom Non-Maximum Suppression to remove duplicate detections
        """
        if len(detections) == 0:
            return detections
        
        # Group by class
        class_groups = defaultdict(list)
        for detection in detections:
            class_groups[detection['class_name']].append(detection)
        
        final_detections = []
        
        for class_name, class_detections in class_groups.items():
            # Sort by confidence
            class_detections.sort(key=lambda x: x['confidence'], reverse=True)
            
            keep = []
            for detection in class_detections:
                should_keep = True
                for kept_detection in keep:
                    if self.calculate_iou(detection['bbox'], kept_detection['bbox']) > iou_threshold:
                        should_keep = False
                        break
                
                if should_keep:
                    keep.append(detection)
            
            final_detections.extend(keep)
        
        return final_detections

    def calculate_iou(self, box1, box2):
        """
        Calculate Intersection over Union (IoU) of two bounding boxes
        """
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        # Calculate intersection area
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0
        
        intersection_area = (x2_i - x1_i) * (y2_i - y1_i)
        
        # Calculate union area
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union_area = area1 + area2 - intersection_area
        
        return intersection_area / union_area if union_area > 0 else 0.0

    def detect_multi_scale(self, image_path, scales=None):
        """
        Detect objects at multiple scales for better accuracy
        Args:
            image_path: Path to image or image array
            scales: List of scale factors, auto-determined if None
        """
        if isinstance(image_path, str):
            image = cv2.imread(image_path)
        else:
            image = image_path
        
        # Auto-determine optimal scales based on image size
        if scales is None:
            height, width = image.shape[:2]
            max_dim = max(height, width)
            
            if max_dim > 2000:
                # Very large images - test multiple smaller scales
                scales = [0.6, 0.8, 1.0]
            elif max_dim > 1000:
                # Large images - test around normal scale  
                scales = [0.8, 1.0, 1.2]
            else:
                # Smaller images - test larger scales
                scales = [1.0, 1.2, 1.5]
        
        print(f"Multi-scale detection with scales: {scales}")
        
        all_detections = []
        
        for scale in scales:
            print(f"Processing scale: {scale}")
            
            # Resize image
            if scale != 1.0:
                new_width = int(image.shape[1] * scale)
                new_height = int(image.shape[0] * scale)
                
                # Use appropriate interpolation
                if scale < 1.0:
                    interpolation = cv2.INTER_AREA
                else:
                    interpolation = cv2.INTER_CUBIC
                    
                scaled_image = cv2.resize(image, (new_width, new_height), interpolation=interpolation)
            else:
                scaled_image = image
            
            # Detect on scaled image
            result = self.detect(scaled_image, enhance=True, return_images=False)
            
            # Scale back coordinates
            if scale != 1.0:
                for detection in result['detections']:
                    bbox = detection['bbox']
                    detection['bbox'] = [
                        int(bbox[0] / scale),
                        int(bbox[1] / scale),
                        int(bbox[2] / scale),
                        int(bbox[3] / scale)
                    ]
                    detection['center'] = [
                        int(detection['center'][0] / scale),
                        int(detection['center'][1] / scale)
                    ]
                    detection['width'] = int(detection['width'] / scale)
                    detection['height'] = int(detection['height'] / scale)
                    detection['area'] = int(detection['area'] / (scale * scale))
                    
                    # Add scale info for debugging
                    detection['detected_at_scale'] = scale
            
            all_detections.extend(result['detections'])
        
        # Apply NMS to combined results with more aggressive IoU threshold
        final_detections = self.apply_custom_nms(all_detections, iou_threshold=0.4)
        
        # Sort by confidence
        final_detections.sort(key=lambda x: x['confidence'], reverse=True)
        
        return {
            'detections': final_detections,
            'total_detections': len(final_detections),
            'unique_classes': list(set([obj['class_name'] for obj in final_detections])),
            'class_counts': self._get_class_counts(final_detections),
            'scales_used': scales
        }

    @staticmethod
    def get_best_ocr_results(detections):
        """
        Get best OCR results for each class - chỉ lấy 1 kết quả tốt nhất cho mỗi class
        """
        best_results = {}
        grouped = defaultdict(list)
        
        for det in detections:
            label = det.get('class_name')
            grouped[label].append(det)
        
        for label, dets in grouped.items():
            # Lấy detection có confidence cao nhất
            best = max(dets, key=lambda d: d.get('confidence', 0))
            best_results[label] = {
                'text': best.get('text', ''),
                'confidence': best.get('confidence', 0),
                'bbox': best.get('bbox', [])
            }
        return best_results
    
    @staticmethod
    def get_best_results_per_location(detections, min_distance=50):
        """
        Lấy kết quả tốt nhất cho mỗi vị trí - tránh trùng lặp tại cùng 1 vị trí
        
        Args:
            detections: List of detection results
            min_distance: Khoảng cách tối thiểu giữa các detections (pixels)
            
        Returns:
            List of best detections, mỗi vị trí chỉ có 1 kết quả tốt nhất
        """
        if not detections:
            return []
        
        # Sort theo confidence giảm dần
        sorted_detections = sorted(detections, key=lambda x: x.get('confidence', 0), reverse=True)
        
        best_results = []
        
        for detection in sorted_detections:
            current_center = detection.get('center', [0, 0])
            current_bbox = detection.get('bbox', [0, 0, 0, 0])
            
            # Kiểm tra xem có detection nào gần đó không
            is_too_close = False
            
            for existing in best_results:
                existing_center = existing.get('center', [0, 0])
                existing_bbox = existing.get('bbox', [0, 0, 0, 0])
                
                # Tính khoảng cách center
                distance = ((current_center[0] - existing_center[0]) ** 2 + 
                           (current_center[1] - existing_center[1]) ** 2) ** 0.5
                
                # Hoặc kiểm tra IoU
                iou = YOLODetector.calculate_iou_static(current_bbox, existing_bbox)
                
                # Nếu quá gần hoặc IoU cao thì bỏ qua
                if distance < min_distance or iou > 0.3:
                    is_too_close = True
                    break
            
            # Chỉ thêm nếu không quá gần với detection đã có
            if not is_too_close:
                best_results.append(detection)
        
        return best_results
    
    @staticmethod
    def calculate_iou_static(box1, box2):
        """
        Static method để tính IoU
        """
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        # Calculate intersection area
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0
        
        intersection_area = (x2_i - x1_i) * (y2_i - y1_i)
        
        # Calculate union area
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union_area = area1 + area2 - intersection_area
        
        return intersection_area / union_area if union_area > 0 else 0.0
    
    @staticmethod
    def get_best_results_by_class_and_location(detections, min_distance=50):
        """
        Lấy kết quả tốt nhất cho mỗi class tại mỗi vị trí
        - Nếu cùng class ở nhiều vị trí khác nhau: lấy tất cả
        - Nếu cùng vị trí có nhiều class: lấy class có confidence cao nhất
        - Nếu cùng class cùng vị trí: lấy confidence cao nhất
        
        Args:
            detections: List of detection results
            min_distance: Khoảng cách tối thiểu giữa các vị trí (pixels)
            
        Returns:
            List of best detections
        """
        if not detections:
            return []
        
        # Nhóm theo class
        grouped_by_class = defaultdict(list)
        for det in detections:
            class_name = det.get('class_name', 'unknown')
            grouped_by_class[class_name].append(det)
        
        final_results = []
        
        # Xử lý từng class
        for class_name, class_detections in grouped_by_class.items():
            # Lấy kết quả tốt nhất cho mỗi vị trí trong class này
            class_best = YOLODetector.get_best_results_per_location(class_detections, min_distance)
            final_results.extend(class_best)
        
        # Sort theo confidence
        final_results.sort(key=lambda x: x.get('confidence', 0), reverse=True)
        
        return final_results

    def _get_class_counts(self, detections):
        """
        Get count of each detected class
        """
        counts = defaultdict(int)
        for detection in detections:
            counts[detection['class_name']] += 1
        return dict(counts)

    def _create_result_images(self, image, detections):
        """
        Create PIL Images for visualization
        Args:
            image: OpenCV image array
            detections: List of detection results
        Returns:
            Dict containing PIL Images
        """
        images = {}
        
        # Original image as PIL
        original_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        images['original'] = Image.fromarray(original_rgb)
        
        # Annotated image
        annotated_image = image.copy()
        for detection in detections:
            bbox = detection['bbox']
            class_name = detection['class_name']
            confidence = detection['confidence']
            
            # Draw bounding box
            cv2.rectangle(annotated_image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
            
            # Draw label
            label = f"{class_name}: {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(annotated_image, (bbox[0], bbox[1] - label_size[1] - 10), 
                         (bbox[0] + label_size[0], bbox[1]), (0, 255, 0), -1)
            cv2.putText(annotated_image, label, (bbox[0], bbox[1] - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        annotated_rgb = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
        images['annotated'] = Image.fromarray(annotated_rgb)
        
        # Individual object crops
        images['crops'] = []
        for i, detection in enumerate(detections):
            bbox = detection['bbox']
            crop = image[bbox[1]:bbox[3], bbox[0]:bbox[2]]
            if crop.size > 0:
                crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                crop_pil = Image.fromarray(crop_rgb)
                images['crops'].append({
                    'image': crop_pil,
                    'class_name': detection['class_name'],
                    'confidence': detection['confidence'],
                    'bbox': bbox
                })
        
        return images

    def get_all_labels_and_positions(self, image_path):
        """
        Get all detected labels with their positions
        Args:
            image_path: Path to input image
        Returns:
            Dict with detailed position information for all detections
        """
        result = self.detect(image_path, get_best_only=False)
        
        labels_info = []
        for detection in result['detections']:
            labels_info.append({
                'label': detection['class_name'],
                'confidence': detection['confidence'],
                'bbox': {
                    'x1': detection['bbox'][0],
                    'y1': detection['bbox'][1], 
                    'x2': detection['bbox'][2],
                    'y2': detection['bbox'][3]
                },
                'center': detection['center'],
                'dimensions': {
                    'width': detection['width'],
                    'height': detection['height'],
                    'area': detection['area']
                },
                'relative_position': self._get_relative_position(detection['center'], image_path)
            })
        
        return {
            'labels_info': labels_info,
            'summary': {
                'total_objects': len(labels_info),
                'unique_classes': result['unique_classes'],
                'class_counts': result['class_counts']
            }
        }

    def _get_relative_position(self, center, image_path):
        """
        Get relative position description (top-left, center, etc.)
        """
        if isinstance(image_path, str):
            try:
                image = cv2.imread(image_path)
                height, width = image.shape[:2]
            except:
                # Fallback
                height, width = 480, 640
        else:
            # Assume it's already an image array
            height, width = image_path.shape[:2]
            
        x, y = center
        
        # Divide image into 3x3 grid
        h_third = height // 3
        w_third = width // 3
        
        v_pos = "top" if y < h_third else "center" if y < 2 * h_third else "bottom"
        h_pos = "left" if x < w_third else "center" if x < 2 * w_third else "right"
        
        if v_pos == "center" and h_pos == "center":
            return "center"
        else:
            return f"{v_pos}-{h_pos}"
if __name__ == "__main__":
                try:
                    # Import ORB aligner (assuming it's available)
                    # from your_orb_module import ORBImageAligner  # Adjust import as needed
                    
                    print("=== ORB Alignment + YOLO Detection Pipeline ===")
                    
                    # Initialize ORB aligner
                    try:
                        aligner = ORBImageAligner(target_dimension=800, orb_features=2000)
                        
                        # Perform alignment
                        base_path = r"C:\WorkSpace\OCRio\data\test\base_cccd_qr.jpg"
                        target_path = r"C:\WorkSpace\OCRio\data\test\01HM00014697_img_1_0a435ecb.png"
                        
                        print("🚀 SIZE-NORMALIZED ORB ALIGNMENT")
                        print("="*50)
                        
                        result = aligner.align(base_path, target_path)
                        aligner.print_result_summary(result)
                        
                        # Show alignment results
                        if result["success"]:
                            try:
                                import matplotlib.pyplot as plt
                                
                                # Create figure with subplots for alignment
                                fig, axes = plt.subplots(2, 2, figsize=(15, 12))
                                
                                # Show aligned image
                                axes[0, 0].imshow(cv2.cvtColor(result["aligned_image"], cv2.COLOR_BGR2RGB))
                                axes[0, 0].set_title(f"Aligned Image (Quality: {result['quality_score']:.3f})")
                                axes[0, 0].axis('off')
                                
                                # Show comparison image
                                axes[0, 1].imshow(cv2.cvtColor(result["comparison_image"], cv2.COLOR_BGR2RGB))
                                axes[0, 1].set_title("Comparison: Base | Target | Aligned")
                                axes[0, 1].axis('off')
                                
                                # Show visualization image
                                axes[1, 0].imshow(cv2.cvtColor(result["visualization_image"], cv2.COLOR_BGR2RGB))
                                axes[1, 0].set_title(f"Feature Matches ({result['inliers']} inliers)")
                                axes[1, 0].axis('off')
                                
                                # Show alignment info
                                axes[1, 1].text(0.1, 0.8, f"Features: {result['features']['base']} vs {result['features']['target']}", fontsize=12)
                                axes[1, 1].text(0.1, 0.7, f"Good matches: {result['good_matches']}", fontsize=12)
                                axes[1, 1].text(0.1, 0.6, f"Inliers: {result['inliers']}", fontsize=12)
                                axes[1, 1].text(0.1, 0.5, f"Inlier ratio: {result['inlier_ratio']:.3f}", fontsize=12)
                                axes[1, 1].text(0.1, 0.4, f"Quality score: {result['quality_score']:.3f}", fontsize=12)
                                axes[1, 1].set_title("Alignment Statistics")
                                axes[1, 1].axis('off')
                                
                                plt.tight_layout()
                                plt.show()
                            except Exception as plt_error:
                                print(f"⚠️ Matplotlib plotting error: {plt_error}")
                            
                            # Now run YOLO detection on aligned image
                            print("\n" + "="*50)
                            print("🎯 YOLO DETECTION ON ALIGNED IMAGE")
                            print("="*50)
                            
                            # Initialize YOLO detector
                            detector = YOLODetector(
                                model_path=r"C:\WorkSpace\OCRio\data\share\models\pt\ocr\OCR_QR_CCCD.pt", 
                                conf_threshold=0.2,
                                iou_threshold=0.3
                            )
                            
                            # Detect on aligned image with best filtering
                            yolo_result = detector.detect(
                                result["aligned_image"], 
                                get_best_only=True,
                                enhance=True, 
                                return_images=True,
                                filter_strategy='best_per_class_and_location'
                            )
                            
                            print(f"YOLO Detections (filtered): {len(yolo_result['detections'])}")
                            print(f"Image info: {yolo_result['image_info']}")
                            
                            for det in yolo_result['detections']:
                                print(f"  - {det['class_name']}: {det['confidence']:.3f} at {det['bbox']}")
                            
                            # Show YOLO results
                            if 'images' in yolo_result:
                                try:
                                    import matplotlib.pyplot as plt
                                    
                                    fig2, axes2 = plt.subplots(1, 2, figsize=(15, 6))
                                    
                                    # Original aligned image
                                    axes2[0].imshow(cv2.cvtColor(result["aligned_image"], cv2.COLOR_BGR2RGB))
                                    axes2[0].set_title("Aligned Image")
                                    axes2[0].axis('off')
                                    
                                    # YOLO annotated image
                                    axes2[1].imshow(yolo_result['images']['annotated'])
                                    axes2[1].set_title(f"YOLO Detections ({len(yolo_result['detections'])} objects)")
                                    axes2[1].axis('off')
                                    
                                    plt.tight_layout()
                                    plt.show()
                                    
                                    # Show individual crops if any
                                    if yolo_result['images']['crops']:
                                        n_crops = len(yolo_result['images']['crops'])
                                        cols = min(4, n_crops)
                                        rows = (n_crops + cols - 1) // cols
                                        
                                        fig3, axes3 = plt.subplots(rows, cols, figsize=(12, 3*rows))
                                        if rows == 1:
                                            axes3 = [axes3] if cols == 1 else axes3
                                        
                                        for i, crop in enumerate(yolo_result['images']['crops']):
                                            row = i // cols
                                            col = i % cols
                                            ax = axes3[row][col] if rows > 1 else axes3[col]
                                            
                                            ax.imshow(crop['image'])
                                            ax.set_title(f"{crop['class_name']}\n(conf: {crop['confidence']:.3f})")
                                            ax.axis('off')
                                        
                                        # Hide unused subplots
                                        for i in range(n_crops, rows * cols):
                                            row = i // cols
                                            col = i % cols
                                            ax = axes3[row][col] if rows > 1 else axes3[col]
                                            ax.axis('off')
                                        
                                        plt.tight_layout()
                                        plt.show()
                                except Exception as plt_error:
                                    print(f"⚠️ Error showing YOLO plots: {plt_error}")
                            
                            # Save results
                            output_dir = r"C:\WorkSpace\OCRio\data\test"
                            try:
                                cv2.imwrite(f"{output_dir}/aligned_result.jpg", result["aligned_image"])
                                if 'images' in yolo_result:
                                    yolo_result['images']['annotated'].save(f"{output_dir}/yolo_detected.jpg")
                                print(f"\nResults saved to: {output_dir}")
                            except Exception as e:
                                print(f"⚠️ Error saving results: {e}")
                                    
                        else:
                            print(f"❌ Alignment failed: {result['error']}")
                            print("Falling back to original YOLO detection...")
                            
                            # Fallback to original image detection
                            detector = YOLODetector(
                                model_path=r"C:\WorkSpace\OCRio\data\share\models\pt\ocr\OCR_QR_CCCD.pt", 
                                conf_threshold=0.1,
                                iou_threshold=0.3
                            )
                            
                            yolo_result = detector.detect(
                                target_path, 
                                get_best_only=True,
                                enhance=True, 
                                return_images=True,
                                filter_strategy='best_per_class_and_location'
                            )
                            print(f"Fallback YOLO Detections (filtered): {len(yolo_result['detections'])}")
                            
                    except ImportError as import_error:
                        print(f"⚠️ ORBImageAligner not available: {import_error}")
                        print("Running YOLO detection only...")
                        
                        # Initialize YOLO detector
                        detector = YOLODetector(
                            model_path=r"C:\WorkSpace\OCRio\data\share\models\pt\ocr\OCR_QR_CCCD.pt", 
                            conf_threshold=0.1,
                            iou_threshold=0.3
                        )
                        
                        image_path = r"C:\WorkSpace\OCRio\data\test\01HM00013944_img_1_f6b82855.png"
                        
                        # Check if image exists
                        if not cv2.imread(image_path) is not None:
                            print(f"❌ Cannot load image: {image_path}")
                            
                        
                        # Check original image size
                        original_img = cv2.imread(image_path)
                        if original_img is not None:
                            h, w = original_img.shape[:2]
                            print(f"Original image size: {w}x{h}")
                        
                        print("\n1. Standard Detection (best per class and location):")
                        result1 = detector.detect(
                            image_path, 
                            get_best_only=True,
                            enhance=True, 
                            return_images=True,
                            filter_strategy='best_per_class_and_location'
                        )
                        print(f"Detections: {len(result1['detections'])}")
                        print(f"Image info: {result1['image_info']}")
                        for det in result1['detections']:
                            print(f"  - {det['class_name']}: {det['confidence']:.3f} at {det['bbox']}")
                        
                        print("\n2. Best per location only:")
                        result2 = detector.detect(
                            image_path,
                            get_best_only=True,
                            enhance=True,
                            filter_strategy='best_per_location'
                        )
                        print(f"Detections: {len(result2['detections'])}")
                        for det in result2['detections']:
                            print(f"  - {det['class_name']}: {det['confidence']:.3f}")
                        
                        print("\n3. Best per class only:")
                        result3 = detector.detect(
                            image_path,
                            get_best_only=True,
                            enhance=True,
                            filter_strategy='best_per_class'
                        )
                        print(f"Detections: {len(result3['detections'])}")
                        for det in result3['detections']:
                            print(f"  - {det['class_name']}: {det['confidence']:.3f}")
                        
                        print("\n4. No filtering (all detections):")
                        result4 = detector.detect(
                            image_path,
                            get_best_only=False,
                            enhance=True,
                            filter_strategy='none'
                        )
                        print(f"Detections: {len(result4['detections'])}")
                        for det in result4['detections']:
                            print(f"  - {det['class_name']}: {det['confidence']:.3f}")
                        
                        # Compare results
                        print("\n=== Filter Strategy Comparison ===")
                        print(f"Best per class+location: {len(result1['detections'])} detections")
                        print(f"Best per location: {len(result2['detections'])} detections") 
                        print(f"Best per class: {len(result3['detections'])} detections")
                        print(f"No filtering: {len(result4['detections'])} detections")
                        
                        # Recommend best strategy
                        if len(result1['detections']) > 0:
                            print(f"✅ Recommended: Use 'best_per_class_and_location' strategy")
                            best_result = result1
                        else:
                            print(f"⚠️ Fallback to 'best_per_location' strategy")
                            best_result = result2
                        
                        # Save test images
                        if 'images' in best_result and len(best_result['detections']) > 0:
                            try:
                                output_dir = r"C:\WorkSpace\OCRio\data\test"
                                
                                # Chỉ lấy detection tốt nhất (confidence cao nhất)
                                best_detection = max(best_result['detections'], key=lambda x: x['confidence'])
                                print(f"\n🏆 Best detection: {best_detection['class_name']} (conf: {best_detection['confidence']:.3f})")
                                
                                # Lưu ảnh annotated chỉ với detection tốt nhất
                                best_result['images']['annotated'].save(f"{output_dir}/output_best_only.jpg")
                                best_result['images']['original'].save(f"{output_dir}/original.jpg")
                                print(f"\nSaved best result images to: {output_dir}")
                                
                                # Chỉ lưu crop của detection tốt nhất
                                best_crop = None
                                for crop in best_result['images']['crops']:
                                    if crop['class_name'] == best_detection['class_name'] and crop['confidence'] == best_detection['confidence']:
                                        best_crop = crop
                                        break
                                
                                if best_crop:
                                    crop_filename = f"{output_dir}/best_crop_{best_crop['class_name']}.jpg"
                                    best_crop['image'].save(crop_filename)
                                    print(f"Saved best crop: {crop_filename}")
                                else:
                                    print("⚠️ Could not find matching crop for best detection")
                                    
                            except Exception as save_error:
                                print(f"⚠️ Error saving files: {save_error}")
                    
                    except Exception as general_error:
                        print(f"❌ Unexpected error in ORB alignment: {general_error}")
                        print("Falling back to YOLO-only detection...")
                        
                except Exception as main_error:
                    print(f"❌ Critical error in main execution: {main_error}")
                    traceback.print_exc()