import cv2
import numpy as np
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from devhub.plugins.onnx.PLOCR import PaddleOCR
from config import OnnxConfig

class OCRProcessor:
    def __init__(self):
        """
        Initialize OCR processor using existing PaddleOCR implementation
        """
        print("Initializing OCR Processor...")
        try:
            self.ocr = PaddleOCR()
            print("✓ PaddleOCR initialized successfully")
        except Exception as e:
            print(f"✗ Failed to initialize PaddleOCR: {e}")
            self.ocr = None
        self.rec_model = None
        
        # Load detection model
        det_model_path = self.model_dir / "detection.onnx"
        if det_model_path.exists():
            self.det_session = ort.InferenceSession(str(det_model_path))
            print(f"Loaded detection model: {det_model_path}")
        else:
            print("Detection model not found")
            
        # Load classification model (text direction)
        cls_model_path = self.model_dir / "classification.onnx"
        if cls_model_path.exists():
            self.cls_session = ort.InferenceSession(str(cls_model_path))
            print(f"Loaded classification model: {cls_model_path}")
        else:
            print("Classification model not found")
            
        # Load recognition model
        rec_model_path = self.model_dir / "recognition.onnx"
        if rec_model_path.exists():
            self.rec_session = ort.InferenceSession(str(rec_model_path))
            print(f"Loaded recognition model: {rec_model_path}")
        else:
            print("Recognition model not found")
            
        # Load character dictionary
        self.char_dict = self.load_char_dict()

    def load_char_dict(self):
        """Load character dictionary for recognition"""
        dict_path = self.model_dir / "rec" / "ppocr_keys_v1.txt"
        if dict_path.exists():
            with open(dict_path, 'r', encoding='utf-8') as f:
                chars = [line.strip() for line in f.readlines()]
            return ['blank'] + chars
        else:
            # Default Vietnamese character set
            chars = list("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
            chars += list("àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ")
            chars += list("ÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ")
            chars += list(" .,!?;:()-[]{}\"'/@#$%^&*+=<>|\\`~")
            return ['blank'] + chars

    def preprocess_image_for_detection(self, image):
        """
        Preprocess image for text detection
        Args:
            image: OpenCV image (BGR)
        Returns:
            Preprocessed image array
        """
        # Resize image while keeping aspect ratio
        h, w = image.shape[:2]
        
        # Target size for detection (usually 640 or 960)
        max_side = 960
        min_side = 32
        
        # Calculate resize ratio
        ratio = min(max_side / max(h, w), max_side / max(h, w))
        new_h = int(h * ratio)
        new_w = int(w * ratio)
        
        # Make sure dimensions are divisible by 32
        new_h = (new_h // 32) * 32
        new_w = (new_w // 32) * 32
        
        # Resize image
        resized_img = cv2.resize(image, (new_w, new_h))
        
        # Normalize
        img_array = resized_img.astype(np.float32)
        img_array = (img_array / 255.0 - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
        
        # Change from HWC to CHW
        img_array = img_array.transpose(2, 0, 1)
        img_array = np.expand_dims(img_array, axis=0).astype(np.float32)
        
        return img_array, (h, w), (new_h, new_w)

    def detect_text_boxes(self, image):
        """
        Detect text bounding boxes
        Args:
            image: OpenCV image (BGR)
        Returns:
            List of text bounding boxes
        """
        if not hasattr(self, 'det_session'):
            return []
            
        # Preprocess image
        input_tensor, original_shape, new_shape = self.preprocess_image_for_detection(image)
        
        # Run inference
        input_name = self.det_session.get_inputs()[0].name
        outputs = self.det_session.run(None, {input_name: input_tensor})
        
        # Post-process results
        pred_map = outputs[0][0][0]  # Get probability map
        
        # Convert probability map to bounding boxes
        boxes = self.postprocess_detection(pred_map, original_shape, new_shape)
        
        return boxes

    def postprocess_detection(self, pred_map, original_shape, new_shape):
        """
        Convert prediction map to bounding boxes
        """
        # Threshold the prediction map
        threshold = 0.3
        binary_map = (pred_map > threshold).astype(np.uint8)
        
        # Find contours
        contours, _ = cv2.findContours(binary_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        boxes = []
        orig_h, orig_w = original_shape
        new_h, new_w = new_shape
        
        # Calculate scale factors
        scale_x = orig_w / new_w
        scale_y = orig_h / new_h
        
        for contour in contours:
            # Get minimum area rectangle
            rect = cv2.minAreaRect(contour)
            box = cv2.boxPoints(rect)
            
            # Scale back to original image size
            box[:, 0] *= scale_x
            box[:, 1] *= scale_y
            
            # Filter out small boxes
            width = np.linalg.norm(box[0] - box[1])
            height = np.linalg.norm(box[1] - box[2])
            
            if width * height > 100:  # Minimum area threshold
                boxes.append(box.astype(np.int32))
        
        return boxes

    def classify_text_direction(self, text_region):
        """
        Classify text direction (0°, 90°, 180°, 270°)
        Args:
            text_region: Cropped text region image
        Returns:
            Angle to rotate (0, 90, 180, 270)
        """
        if not hasattr(self, 'cls_session'):
            return 0
            
        # Preprocess for classification
        h, w = text_region.shape[:2]
        
        # Resize to fixed size (usually 48x192 for classification)
        target_h, target_w = 48, 192
        resized = cv2.resize(text_region, (target_w, target_h))
        
        # Normalize
        img_array = resized.astype(np.float32) / 255.0
        img_array = (img_array - 0.5) / 0.5
        
        # Change from HWC to CHW
        img_array = img_array.transpose(2, 0, 1)
        img_array = np.expand_dims(img_array, axis=0)
        
        # Run inference
        input_name = self.cls_session.get_inputs()[0].name
        outputs = self.cls_session.run(None, {input_name: img_array})
        
        # Get predicted class
        pred_class = np.argmax(outputs[0][0])
        confidence = np.max(outputs[0][0])
        
        # Convert class to angle (assuming 2-class model: 0=normal, 1=180°)
        if confidence > 0.9 and pred_class == 1:
            return 180
        else:
            return 0

    def rotate_image(self, image, angle):
        """
        Rotate image by given angle
        """
        if angle == 0:
            return image
        elif angle == 90:
            return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        elif angle == 180:
            return cv2.rotate(image, cv2.ROTATE_180)
        elif angle == 270:
            return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        else:
            # Custom angle rotation
            h, w = image.shape[:2]
            center = (w // 2, h // 2)
            matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            return cv2.warpAffine(image, matrix, (w, h))

    def recognize_text(self, text_region):
        """
        Recognize text from image region
        Args:
            text_region: Cropped and oriented text region
        Returns:
            Recognized text and confidence
        """
        if not hasattr(self, 'rec_session'):
            return "", 0.0
            
        # Preprocess for recognition
        h, w = text_region.shape[:2]
        
        # Resize while keeping aspect ratio (height = 48, width proportional)
        target_h = 48
        ratio = target_h / h
        target_w = max(int(w * ratio), 1)
        
        # Limit maximum width
        max_w = 320
        if target_w > max_w:
            target_w = max_w
            
        resized = cv2.resize(text_region, (target_w, target_h))
        
        # Pad to fixed width if necessary
        if target_w < max_w:
            pad_w = max_w - target_w
            resized = cv2.copyMakeBorder(resized, 0, 0, 0, pad_w, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        
        # Ensure 3 channels (BGR)
        if len(resized.shape) == 2:
            resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
        elif len(resized.shape) == 3 and resized.shape[2] == 4:
            resized = cv2.cvtColor(resized, cv2.COLOR_BGRA2BGR)
            
        # Normalize
        img_array = resized.astype(np.float32) / 255.0
        img_array = (img_array - 0.5) / 0.5
        
        # Change from HWC to CHW
        img_array = img_array.transpose(2, 0, 1)
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dim
        
        # Run inference
        input_name = self.rec_session.get_inputs()[0].name
        outputs = self.rec_session.run(None, {input_name: img_array})
        
        # Decode prediction
        text, confidence = self.decode_recognition_result(outputs[0])
        
        return text, confidence

    def decode_recognition_result(self, pred):
        """
        Decode recognition model output to text
        """
        # Get character indices (remove duplicates and blanks)
        char_indices = []
        for i in range(pred.shape[1]):
            char_idx = np.argmax(pred[0, i, :])
            if char_idx != 0 and (not char_indices or char_idx != char_indices[-1]):
                char_indices.append(char_idx)
        
        # Convert indices to characters
        text = ""
        confidences = []
        
        for idx in char_indices:
            if idx < len(self.char_dict):
                text += self.char_dict[idx]
                confidences.append(np.max(pred[0, :, idx]))
        
        # Calculate average confidence
        avg_confidence = np.mean(confidences) if confidences else 0.0
        
        return text, float(avg_confidence)

    def extract_text_region(self, image, box):
        """
        Extract text region from image using 4-point perspective transform
        """
        # Order points: top-left, top-right, bottom-right, bottom-left
        box = self.order_points(box)
        
        # Calculate width and height of the region
        width_top = np.linalg.norm(box[1] - box[0])
        width_bottom = np.linalg.norm(box[2] - box[3])
        width = int(max(width_top, width_bottom))
        
        height_left = np.linalg.norm(box[3] - box[0])
        height_right = np.linalg.norm(box[2] - box[1])
        height = int(max(height_left, height_right))
        
        # Define destination points
        dst_points = np.array([
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1]
        ], dtype=np.float32)
        
        # Get perspective transform matrix
        matrix = cv2.getPerspectiveTransform(box.astype(np.float32), dst_points)
        
        # Apply perspective transform
        warped = cv2.warpPerspective(image, matrix, (width, height))
        
        return warped

    def order_points(self, pts):
        """
        Order points in clockwise order: top-left, top-right, bottom-right, bottom-left
        """
        # Sort points by x-coordinate
        x_sorted = pts[np.argsort(pts[:, 0]), :]
        
        # Get leftmost and rightmost points
        left_most = x_sorted[:2, :]
        right_most = x_sorted[2:, :]
        
        # Sort leftmost by y-coordinate
        left_most = left_most[np.argsort(left_most[:, 1]), :]
        top_left, bottom_left = left_most
        
        # Sort rightmost by y-coordinate  
        right_most = right_most[np.argsort(right_most[:, 1]), :]
        top_right, bottom_right = right_most
        
        return np.array([top_left, top_right, bottom_right, bottom_left])

    def process_image(self, image_path, visualize=True):
        """
        Complete OCR pipeline: detect -> classify -> recognize
        Args:
            image_path: Path to input image
            visualize: Whether to create visualization
        Returns:
            OCR results and optionally visualization image
        """
        # Load image
        if isinstance(image_path, str):
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
        else:
            image = image_path
        
        print(f"Processing image of size: {image.shape[:2]}")
        
        # Step 1: Detect text boxes
        print("Step 1: Detecting text boxes...")
        text_boxes = self.detect_text_boxes(image)
        print(f"Found {len(text_boxes)} text regions")
        
        # Step 2: Process each text region
        ocr_results = []
        vis_image = image.copy() if visualize else None
        
        for i, box in enumerate(text_boxes):
            print(f"Processing region {i+1}/{len(text_boxes)}")
            
            # Extract text region
            text_region = self.extract_text_region(image, box)
            
            if text_region.size == 0:
                continue
                
            # Step 3: Classify text direction
            rotation_angle = self.classify_text_direction(text_region)
            
            # Step 4: Rotate if necessary
            if rotation_angle != 0:
                text_region = self.rotate_image(text_region, rotation_angle)
                print(f"  Rotated by {rotation_angle}°")
            
            # Step 5: Recognize text
            text, confidence = self.recognize_text(text_region)
            
            if text.strip():  # Only keep non-empty results
                result = {
                    'text': text.strip(),
                    'confidence': confidence,
                    'bbox': box.tolist(),
                    'rotation': rotation_angle
                }
                ocr_results.append(result)
                print(f"  Text: '{text}' (confidence: {confidence:.3f})")
                
                # Draw on visualization
                if visualize:
                    # Draw bounding box
                    cv2.polylines(vis_image, [box], True, (0, 255, 0), 2)
                    
                    # Draw text
                    text_pos = (int(box[0][0]), int(box[0][1]) - 10)
                    cv2.putText(vis_image, f"{text} ({confidence:.2f})", 
                              text_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        results = {
            'texts': ocr_results,
            'total_regions': len(text_boxes),
            'recognized_regions': len(ocr_results)
        }
        
        if visualize:
            results['visualization'] = vis_image
            
        return results

    def save_results(self, results, output_path):
        """
        Save OCR results to JSON file
        """
        # Remove visualization from results for JSON serialization
        json_results = {k: v for k, v in results.items() if k != 'visualization'}
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(json_results, f, ensure_ascii=False, indent=2)
        
        print(f"Results saved to: {output_path}")


def test_paddle_ocr():
    """
    Test PaddleOCR processor
    """
    # Initialize processor
    processor = PaddleOCRProcessor()
    
    # Test image path
    image_path = r"C:\WorkSpace\OCRio\data\test\01HM00013944_img_1_f6b82855.png"
    
    try:
        # Process image
        results = processor.process_image(image_path, visualize=True)
        
        print("\n=== OCR Results ===")
        print(f"Total text regions detected: {results['total_regions']}")
        print(f"Successfully recognized: {results['recognized_regions']}")
        
        print("\nRecognized texts:")
        for i, result in enumerate(results['texts']):
            print(f"{i+1}. '{result['text']}' (confidence: {result['confidence']:.3f})")
        
        # Save visualization
        if 'visualization' in results:
            output_path = r"C:\WorkSpace\OCRio\data\test\ocr_result.jpg"
            cv2.imwrite(output_path, results['visualization'])
            print(f"\nVisualization saved to: {output_path}")
        
        # Save JSON results
        json_path = r"C:\WorkSpace\OCRio\data\test\ocr_results.json"
        processor.save_results(results, json_path)
        
    except Exception as e:
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_paddle_ocr()