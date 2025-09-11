
import os
from argparse import ArgumentParser
from warnings import filterwarnings
import sys

import cv2
import numpy

from devhub.plugins.onnx.nets import nn
from devhub.plugins.onnx.utils import util
from config import OnnxConfig
filterwarnings("ignore")

class PaddleOCR:
    def extract_text_with_confidence_v2(self, image_array, language='en', bbox=None, use_region_detect=False):
        """
        Extract text with confidence scores, hỗ trợ tham số use_region_detect.
        Args:
            image_array: numpy array of image
            language: language code
            bbox: [x1, y1, x2, y2] - nếu có, chỉ quét vùng bbox trên ảnh gốc
            use_region_detect: nếu True, luôn nhận diện toàn bộ ảnh
        Returns:
            list: List of text strings
        """
        try:
            # Chỉ hỗ trợ tiếng Anh cho PaddleOCR
            if language not in ['en', 'english']:
                print(f"PaddleOCR chỉ hỗ trợ tiếng Anh, đã switch từ {language} sang 'en'")
            # Nếu use_region_detect, luôn nhận diện toàn bộ ảnh
            if use_region_detect:
                result = self.process_pipeline(image_array, steps=['detect', 'classify', 'recognize'])
            elif bbox is not None and len(bbox) == 4:
                x1, y1, x2, y2 = bbox
                region_image = image_array[y1:y2, x1:x2]
                result = self.process_pipeline(region_image, steps=['detect', 'classify', 'recognize'])
            else:
                result = self.process_pipeline(image_array, steps=['detect', 'classify', 'recognize'])
            if not result.get("texts"):
                return []
            formatted_results = []
            def is_number(val):
                try:
                    float(val)
                    return True
                except:
                    return False
            for text_item in result["texts"]:
                try:
                    if isinstance(text_item, dict) and "text" in text_item:
                        formatted_results.append(str(text_item["text"]))
                    elif isinstance(text_item, (tuple, list)):
                        texts = [str(x) for x in text_item if isinstance(x, str) and not is_number(x)]
                        if texts:
                            formatted_results.append(" ".join(texts))
                    elif isinstance(text_item, str):
                        if not is_number(text_item):
                            formatted_results.append(text_item)
                except Exception as item_error:
                    print(f"Error processing text item {text_item}: {item_error}")
                    pass
            return formatted_results
        except Exception as e:
            print(f"PaddleOCR v2 error: {e}")
            return []
    def __init__(self):
        self.detection = nn.Detection(OnnxConfig().get_model("detection"))
        self.recognition = nn.Recognition(OnnxConfig().get_model("recognition"))
        self.classification = nn.Classification(OnnxConfig().get_model("classification"))
    
    def _select_best_text(self, texts, bbox, logger=None, confidence_threshold=0.7):
        """
        Select the best text from a list, prioritizing highest confidence, then closest to bbox center, then longest text.
        Args:
            texts: list of dicts with 'text' and 'confidence'
            bbox: [x1, y1, x2, y2]
            logger: logging function
            confidence_threshold: float
        Returns:
            dict: best text dict
        """
        import math
        if not texts:
            return None
        # Calculate bbox center
        if bbox and len(bbox) == 4:
            cx = (bbox[0] + bbox[2]) / 2
            cy = (bbox[1] + bbox[3]) / 2
        else:
            cx, cy = None, None
        # Prepare list with distance
        enriched = []

        for t in texts:
            conf = t.get('confidence', 0.8)
            txt = t.get('text', '')
            dist = None
            if cx is not None and cy is not None and 'bbox' in t and t['bbox']:
                tx = (t['bbox'][0] + t['bbox'][2]) / 2
                ty = (t['bbox'][1] + t['bbox'][3]) / 2
                dist = math.hypot(tx - cx, ty - cy)
            enriched.append({
                'text': txt,
                'confidence': conf,
                'distance': dist,
                'length': len(txt),
                'bbox': t.get('bbox', bbox)
            })
        # Logging all candidates
        if logger:
            logger(f"Candidates for bbox {bbox}:" )
            for e in enriched:
                logger(f"  Text: '{e['text']}', Conf: {e['confidence']}, Dist: {e['distance']}, Len: {e['length']}, BBox: {e['bbox']}")
        # Filter by confidence threshold
        filtered = [e for e in enriched if e['confidence'] >= confidence_threshold]
        if not filtered:
            filtered = enriched
        # Sort by confidence desc, then distance asc, then length desc
        filtered.sort(key=lambda x: (-x['confidence'], x['distance'] if x['distance'] is not None else 1e9, -x['length']))
        return filtered[0]

    def _convert_numpy_types(self, obj):
        """Recursively convert numpy types to Python native types"""
        import numpy as np
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            try:
                return float(obj)
            except Exception:
                return 0.0
        elif isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, list):
            return [self._convert_numpy_types(item) for item in obj]
        elif isinstance(obj, tuple):
            return tuple(self._convert_numpy_types(item) for item in obj)
        elif isinstance(obj, dict):
            return {key: self._convert_numpy_types(value) for key, value in obj.items()}
        else:
            return obj
    
    def detect_text_regions(self, image_path_or_array):
        """
        Phát hiện vùng chứa text trong ảnh
        Args:
            image_path_or_array: Đường dẫn ảnh hoặc numpy array
        Returns:
            list: Danh sách các điểm tọa độ của vùng text
        """
        if isinstance(image_path_or_array, str):
            frame = cv2.imread(image_path_or_array)
        else:
            frame = image_path_or_array.copy()
        
        if frame is None:
            raise ValueError("Cannot load image")
        
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB, frame)  # inplace
        points = self.detection(frame)
        points = util.sort_polygon(list(points))
        
        return self._convert_numpy_types(points)
    
    def classify_text_orientation(self, image_path_or_array, text_regions=None):
        """
        Phân loại hướng của text (xoay text về đúng hướng)
        Args:
            image_path_or_array: Đường dẫn ảnh hoặc numpy array
            text_regions: Các vùng text đã được phát hiện (nếu có)
        Returns:
            tuple: (cropped_images, angles) - ảnh đã cắt và góc xoay
        """
        if isinstance(image_path_or_array, str):
            frame = cv2.imread(image_path_or_array)
        else:
            frame = image_path_or_array.copy()
        
        if frame is None:
            raise ValueError("Cannot load image")
        
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB, frame)
        
        # Nếu chưa có text regions, phát hiện trước
        if text_regions is None:
            points = self.detection(frame)
            points = util.sort_polygon(list(points))
        else:
            points = text_regions
        
        # Convert points to numpy arrays to avoid list subtraction errors
        import numpy as np
        converted_points = []
        for point_set in points:
            if isinstance(point_set, list):
                converted_points.append(np.array(point_set, dtype=np.float32))
            else:
                converted_points.append(point_set.astype(np.float32))
        points = converted_points
        
        # Cắt ảnh theo vùng text
        cropped_images = [util.crop_image(frame, x) for x in points]
        
        # Phân loại hướng và xoay ảnh
        cropped_images, angles = self.classification(cropped_images)
        
        return cropped_images, self._convert_numpy_types(angles)
    
    def recognize_text(self, cropped_images):
        """
        Nhận diện text từ các ảnh đã được cắt và xoay
        Args:
            cropped_images: Danh sách các ảnh đã được cắt
        Returns:
            list: Kết quả nhận diện text
        """
        results = self.recognition(cropped_images)
        return self._convert_numpy_types(results)
    
    def detect_only(self, image_path_or_array):
        """
        Chỉ phát hiện vùng text (không nhận diện nội dung)
        Args:
            image_path_or_array: Đường dẫn ảnh hoặc numpy array
        Returns:
            dict: Thông tin vùng text
        """
        points = self.detect_text_regions(image_path_or_array)
        
        return {
            "text_regions": points,
            "region_count": len(points),
            "status": "detection_only"
        }
    
    def detect_and_classify(self, image_path_or_array):
        """
        Phát hiện vùng text và phân loại hướng
        Args:
            image_path_or_array: Đường dẫn ảnh hoặc numpy array
        Returns:
            dict: Thông tin vùng text và góc xoay
        """
        if isinstance(image_path_or_array, str):
            frame = cv2.imread(image_path_or_array)
        else:
            frame = image_path_or_array.copy()
        
        points = self.detect_text_regions(frame)
        cropped_images, angles = self.classify_text_orientation(frame, points)
        
        return {
            "text_regions": points,
            "angles": angles,
            "region_count": len(points),
            "status": "detection_and_classification"
        }
    
    def ocr_only(self, cropped_images):
        """
        Chỉ nhận diện text từ các ảnh đã được cắt sẵn
        Args:
            cropped_images: Danh sách các ảnh đã được cắt
        Returns:
            dict: Kết quả nhận diện
        """
        results = self.recognize_text(cropped_images)
        
        return {
            "texts": results,
            "text_count": len(results),
            "status": "ocr_only"
        }
    
    def process_image(self, filepath, save_output=False):
        """
        Xử lý ảnh đầy đủ: phát hiện -> phân loại -> nhận diện
        Args:
            filepath: Đường dẫn ảnh
            save_output: Có lưu kết quả không
        Returns:
            dict: Kết quả đầy đủ
        """
        frame = cv2.imread(filepath) 
        if frame is None:
            raise ValueError("Cannot load image")
        
        image = frame.copy()
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB, frame)  # inplace

        # Bước 1: Phát hiện vùng text
        points = self.detection(frame)
        points = util.sort_polygon(list(points))

        # Bước 2: Cắt ảnh và phân loại hướng
        cropped_images = [util.crop_image(frame, x) for x in points]
        cropped_images, angles = self.classification(cropped_images)
        
        # Bước 3: Nhận diện text
        results = self.recognition(cropped_images)

        # Convert numpy types
        results = self._convert_numpy_types(results)
        points = self._convert_numpy_types(points)
        angles = self._convert_numpy_types(angles)
        
        return {
            "texts": results,
            "text_regions": points,
            "angles": angles,
            "text_count": len(results),
            "status": "full_process"
        }
    @staticmethod
    def _is_number(val):
        try:
            float(val)
            return True
        except Exception:
            return False
    def process_pipeline(self, image_path_or_array, steps=None):
        """
        Pipeline xử lý linh hoạt
        Args:
            image_path_or_array: Đường dẫn ảnh hoặc numpy array
            steps: Danh sách các bước ['detect', 'classify', 'recognize']
        Returns:
            dict: Kết quả theo các bước được chọn
        """
        if steps is None:
            steps = ['detect', 'classify', 'recognize']
        
        if isinstance(image_path_or_array, str):
            frame = cv2.imread(image_path_or_array)
        else:
            frame = image_path_or_array.copy()
        
        if frame is None:
            raise ValueError("Cannot load image")
        
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB, frame)
        result = {"status": f"pipeline_{'-'.join(steps)}"}
        
        if 'detect' in steps:
            points = self.detection(frame)
            points = util.sort_polygon(list(points))
            result["text_regions"] = self._convert_numpy_types(points)
            result["region_count"] = len(points)
        
        if 'classify' in steps:
            if 'detect' not in steps:
                raise ValueError("Classification requires detection step")
            
            cropped_images = [util.crop_image(frame, x) for x in points]
            cropped_images, angles = self.classification(cropped_images)
            result["angles"] = self._convert_numpy_types(angles)
            result["cropped_images"] = cropped_images  # Keep for recognition
        
        if 'recognize' in steps:
            if 'classify' not in steps:
                if 'detect' not in steps:
                    raise ValueError("Recognition requires detection step")
                cropped_images = [util.crop_image(frame, x) for x in points]
                cropped_images, angles = self.classification(cropped_images)
            
            texts = self.recognition(cropped_images)
            result["texts"] = self._convert_numpy_types(texts)
            result["text_count"] = len(texts)
            
            # Remove cropped_images from result if it exists
            if "cropped_images" in result:
                del result["cropped_images"]
        
        return result
    
    def extract_text_with_coordinates(self, image_array, language='en'):
        """
        Extract text with both coordinates and confidence scores
        Args:
            image_array: numpy array of image
            language: language code
        Returns:
            list: List of dictionaries with 'text', 'confidence', and 'bbox' keys
        """
        import logging
        logger = logging.getLogger("PaddleOCR")
        try:
            # Process the image through full pipeline
            result = self.process_pipeline(image_array, steps=['detect', 'classify', 'recognize'])
            regions = result.get("text_regions", [])
            texts = result.get("texts", [])
            all_results = []
            # Nếu không có texts, trả về bbox YOLO với text rỗng
            if not texts and regions:
                for region in regions:
                    if isinstance(region, (list, tuple)) and len(region) >= 4:
                        x_coords = [point[0] for point in region]
                        y_coords = [point[1] for point in region]
                        bbox = [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]
                    else:
                        bbox = None
                    all_results.append({
                        "text": "",
                        "confidence": 0.0,
                        "bbox": bbox
                    })
                logger.info(f"No OCR text found, returning YOLO bbox only: {all_results}")
                return all_results
            # Nếu có cả texts và regions
            for i, (text_item, region) in enumerate(zip(texts, regions)):
                try:
                    if isinstance(region, (list, tuple)) and len(region) >= 4:
                        x_coords = [point[0] for point in region]
                        y_coords = [point[1] for point in region]
                        bbox = [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]
                    else:
                        bbox = None
                    candidates = []
                    if isinstance(text_item, dict) and "text" in text_item:
                        text_content = str(text_item["text"])
                        conf_val = text_item.get("confidence", 0.8)
                        confidence = float(conf_val) if self._is_number(conf_val) else 0.8
                        candidates.append({"text": text_content, "confidence": confidence, "bbox": bbox})
                    elif isinstance(text_item, (tuple, list)) and len(text_item) >= 2:
                        text_content = str(text_item[0]) if text_item[0] else ""
                        confidence_part = text_item[1]
                        if isinstance(confidence_part, (list, tuple)) and len(confidence_part) > 0:
                            for c in confidence_part:
                                if self._is_number(c):
                                    candidates.append({"text": text_content, "confidence": float(c), "bbox": bbox})
                        else:
                            conf_val = float(confidence_part) if self._is_number(confidence_part) else 0.8
                            candidates.append({"text": text_content, "confidence": conf_val, "bbox": bbox})
                    else:
                        candidates.append({"text": str(text_item), "confidence": 0.8, "bbox": bbox})
                    logger.info(f"Region {i} bbox {bbox}: candidates: {candidates}")
                    best = self._select_best_text(candidates, bbox, logger=logger.info)
                    if best:
                        all_results.append(best)
                except Exception as item_error:
                    logger.error(f"Error processing text item {i}: {item_error}")
                    continue
            logger.info(f"All selected results: {all_results}")
            return all_results
        except Exception as e:
            logger.error(f"Error in extract_text_with_coordinates: {e}")
            return []

    def extract_text_with_confidence(self, image_array, language='en', bbox=None):
        """
        Extract text with confidence scores (tương thích với CustomOCRService)
        Args:
            image_array: numpy array of image
            language: language code - chỉ hỗ trợ English
            bbox: [x1, y1, x2, y2] - nếu có, chỉ quét vùng bbox trên ảnh gốc
        Returns:
            list: List of dictionaries with 'text' and 'confidence' keys
        """
        try:
            # Chỉ hỗ trợ tiếng Anh cho PaddleOCR
            if language not in ['en', 'english']:
                print(f"PaddleOCR chỉ hỗ trợ tiếng Anh, đã switch từ {language} sang 'en'")
            # Nếu có bbox, chỉ quét vùng bbox trên ảnh gốc
            if bbox is not None and len(bbox) == 4:
                x1, y1, x2, y2 = bbox
                region_image = image_array[y1:y2, x1:x2]
                result = self.process_pipeline(region_image, steps=['detect', 'classify', 'recognize'])
            else:
                result = self.process_pipeline(image_array, steps=['detect', 'classify', 'recognize'])
            if not result.get("texts"):
                return []
            formatted_results = []
            def is_number(val):
                try:
                    float(val)
                    return True
                except:
                    return False
            for text_item in result["texts"]:
                try:
                    # Chỉ lấy text, loại bỏ bbox và confidence
                    if isinstance(text_item, dict) and "text" in text_item:
                        formatted_results.append(str(text_item["text"]))
                    elif isinstance(text_item, (tuple, list)):
                        # Lọc lấy các phần tử là chuỗi (không phải số)
                        texts = [str(x) for x in text_item if isinstance(x, str) and not is_number(x)]
                        if texts:
                            formatted_results.append(" ".join(texts))
                        # Nếu không có chuỗi nào, bỏ qua
                    elif isinstance(text_item, str):
                        if not is_number(text_item):
                            formatted_results.append(text_item)
                    # Nếu là số hoặc list số, bỏ qua
                except Exception as item_error:
                    print(f"Error processing text item {text_item}: {item_error}")
                    pass
            return formatted_results
        except Exception as e:
            print(f"PaddleOCR error: {e}")
            return []

