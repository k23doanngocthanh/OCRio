
import os
from argparse import ArgumentParser
from warnings import filterwarnings
import sys

import cv2
import numpy

from nets import nn
from utils import util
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
        try:
            # Process the image through full pipeline
            result = self.process_pipeline(image_array, steps=['detect', 'classify', 'recognize'])
            
            regions = result.get("text_regions", [])
            texts = result.get("texts", [])
            
            print(f"DEBUG: {len(regions)} regions, {len(texts)} texts")
            print(f"DEBUG: texts type: {type(texts)}")
            
            all_results = []
            
            # Nếu có text_regions và texts nhưng số lượng không khớp
            if regions and texts:
                # Nếu texts là tuple/list và có nhiều phần tử
                if isinstance(texts, (tuple, list)) and len(texts) > 0:
                    # Lấy phần tử đầu tiên của texts (thường là danh sách text thực sự)
                    actual_texts = texts[0] if isinstance(texts[0], list) else texts
                    print(f"DEBUG: actual_texts length: {len(actual_texts)}")
                    
                    # Ghép regions với actual_texts
                    for i, region in enumerate(regions):
                        try:
                            if isinstance(region, (list, tuple)) and len(region) >= 4:
                                x_coords = [point[0] for point in region]
                                y_coords = [point[1] for point in region]
                                bbox = [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]
                            else:
                                bbox = None
                            
                            # Lấy text tương ứng với region này
                            text_content = ""
                            confidence = 0.8
                            
                            if i < len(actual_texts):
                                text_item = actual_texts[i]
                                if isinstance(text_item, str):
                                    text_content = text_item
                                elif isinstance(text_item, dict) and "text" in text_item:
                                    text_content = str(text_item["text"])
                                    confidence = text_item.get("confidence", 0.8)
                                elif isinstance(text_item, (list, tuple)) and len(text_item) >= 2:
                                    text_content = str(text_item[0])
                                    if isinstance(text_item[1], (int, float)):
                                        confidence = float(text_item[1])
                                else:
                                    text_content = str(text_item)
                            
                            if text_content and bbox:
                                all_results.append({
                                    "text": text_content,
                                    "confidence": confidence,
                                    "bbox": bbox
                                })
                                print(f"DEBUG: Added text '{text_content[:50]}...' at bbox {bbox}")
                        
                        except Exception as item_error:
                            print(f"Error processing region {i}: {item_error}")
                            continue
                            
            print(f"DEBUG: Final results count: {len(all_results)}")
            return all_results
            
        except Exception as e:
            print(f"Error in extract_text_with_coordinates: {e}")
            import traceback
            traceback.print_exc()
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

    def scan_image_with_bbox(self, image_path_or_array, bbox_list, return_coordinates=False):
        """
        Quét OCR trên toàn bộ ảnh gốc nhưng chỉ lấy text trong vùng bbox xác định
        Args:
            image_path_or_array: Đường dẫn ảnh hoặc numpy array
            bbox_list: Danh sách bbox [[x1, y1, x2, y2], ...] hoặc bbox đơn [x1, y1, x2, y2]
            return_coordinates: Có trả về tọa độ không
        Returns:
            list: Kết quả OCR cho từng bbox
        """
        try:
            # Load image
            if isinstance(image_path_or_array, str):
                image = cv2.imread(image_path_or_array)
                if image is None:
                    raise ValueError(f"Cannot load image: {image_path_or_array}")
            else:
                image = image_path_or_array.copy()
            
            # Get image dimensions
            h, w = image.shape[:2]
            print(f"Original image size: {w}x{h}")
            
            # Normalize bbox_list to list of bboxes
            if len(bbox_list) > 0 and isinstance(bbox_list[0], (int, float)):
                # Single bbox: [x1, y1, x2, y2]
                bbox_list = [bbox_list]
            
            # Quét OCR trên toàn bộ ảnh một lần duy nhất để giữ chất lượng
            print("Scanning full image for OCR...")
            if return_coordinates:
                all_ocr_results = self.extract_text_with_coordinates(image)
            else:
                # Cần dùng extract_text_with_coordinates để có tọa độ filter
                all_ocr_results = self.extract_text_with_coordinates(image)
            
            print(f"Found {len(all_ocr_results)} total text regions in image")
            
            # Debug: In ra tọa độ của tất cả text regions
            for j, ocr_result in enumerate(all_ocr_results):
                if 'bbox' in ocr_result:
                    bbox_coords = ocr_result['bbox']
                    text_content = ocr_result.get('text', '')
                    print(f"  Text region {j+1}: {bbox_coords} - '{text_content[:50]}...'")
                else:
                    print(f"  Text region {j+1}: No bbox - '{ocr_result.get('text', '')[:50]}...'")
            print()
            
            results = []
            
            for i, bbox in enumerate(bbox_list):
                try:
                    if len(bbox) != 4:
                        print(f"Warning: Invalid bbox format {bbox}")
                        continue
                    
                    x1, y1, x2, y2 = [int(coord) for coord in bbox]
                    
                    print(f"Processing bbox {i+1}/{len(bbox_list)}: [{x1}, {y1}, {x2}, {y2}]")
                    
                    # Validate bbox coordinates
                    x1 = max(0, min(x1, w-1))
                    y1 = max(0, min(y1, h-1))
                    x2 = max(x1+1, min(x2, w))
                    y2 = max(y1+1, min(y2, h))
                    
                    print(f"Validated bbox: [{x1}, {y1}, {x2}, {y2}]")
                    
                    # Lọc text nằm trong bbox này
                    texts_in_bbox = []
                    
                    for ocr_result in all_ocr_results:
                        if 'bbox' in ocr_result:
                            # Lấy tọa độ text
                            text_bbox = ocr_result['bbox']
                            if len(text_bbox) >= 4:
                                tx1, ty1, tx2, ty2 = text_bbox[:4]
                                
                                # Kiểm tra text có nằm trong bbox không
                                # Text center point
                                text_center_x = (tx1 + tx2) / 2
                                text_center_y = (ty1 + ty2) / 2
                                
                                # Hoặc kiểm tra overlap
                                overlap_x = max(0, min(x2, tx2) - max(x1, tx1))
                                overlap_y = max(0, min(y2, ty2) - max(y1, ty1))
                                overlap_area = overlap_x * overlap_y
                                
                                # Text area
                                text_area = (tx2 - tx1) * (ty2 - ty1)
                                
                                # Nếu text center nằm trong bbox hoặc có overlap > 50%
                                if ((x1 <= text_center_x <= x2 and y1 <= text_center_y <= y2) or 
                                    (overlap_area > 0.5 * text_area)):
                                    
                                    if return_coordinates:
                                        result_item = ocr_result.copy()
                                        result_item['region_bbox'] = bbox
                                        texts_in_bbox.append(result_item)
                                    else:
                                        texts_in_bbox.append({
                                            'text': ocr_result.get('text', ''),
                                            'confidence': ocr_result.get('confidence', 0)
                                        })
                    
                    results.append({
                        'region_bbox': bbox,
                        'texts': texts_in_bbox,
                        'region_index': i
                    })
                    
                    print(f"Found {len(texts_in_bbox)} text(s) in bbox {i+1}")
                    for j, text_result in enumerate(texts_in_bbox):
                        if isinstance(text_result, dict):
                            print(f"  Text {j+1}: '{text_result.get('text', '')}' (conf: {text_result.get('confidence', 0):.3f})")
                        else:
                            print(f"  Text {j+1}: '{text_result}'")
                    
                except Exception as bbox_error:
                    print(f"Error processing bbox {bbox}: {bbox_error}")
                    import traceback
                    traceback.print_exc()
                    results.append({
                        'region_bbox': bbox,
                        'texts': [],
                        'region_index': i,
                        'error': str(bbox_error)
                    })
                    continue
            
            return results
            
        except Exception as e:
            print(f"Error in scan_image_with_bbox: {e}")
            import traceback
            traceback.print_exc()
            return []

    def scan_single_bbox(self, image_path_or_array, bbox, language='en'):
        """
        Quét OCR cho một bbox đơn lẻ
        Args:
            image_path_or_array: Đường dẫn ảnh hoặc numpy array
            bbox: [x1, y1, x2, y2]
            language: Ngôn ngữ (chỉ hỗ trợ 'en')
        Returns:
            dict: Kết quả OCR
        """
        results = self.scan_image_with_bbox(image_path_or_array, [bbox], return_coordinates=True)
        
        if results:
            return results[0]
        else:
            return {
                'region_bbox': bbox,
                'texts': [],
                'region_index': 0,
                'error': 'No results found'
            }

    def batch_scan_with_bboxes(self, image_path_or_array, bbox_dict):
        """
        Quét OCR với dictionary các bbox có nhãn
        Args:
            image_path_or_array: Đường dẫn ảnh hoặc numpy array
            bbox_dict: {'label1': [x1, y1, x2, y2], 'label2': [x1, y1, x2, y2], ...}
        Returns:
            dict: Kết quả OCR theo nhãn
        """
        try:
            results = {}
            
            for label, bbox in bbox_dict.items():
                print(f"\nProcessing {label}: {bbox}")
                
                result = self.scan_single_bbox(image_path_or_array, bbox)
                
                # Extract just the text strings for easier use
                texts = []
                for text_result in result.get('texts', []):
                    if isinstance(text_result, dict):
                        text = text_result.get('text', '').strip()
                        if text:
                            texts.append(text)
                    elif isinstance(text_result, str):
                        text = text_result.strip()
                        if text:
                            texts.append(text)
                
                results[label] = {
                    'bbox': bbox,
                    'texts': texts,
                    'best_text': texts[0] if texts else '',
                    'full_result': result
                }
                
                print(f"  Found: {texts}")
            
            return results
            
        except Exception as e:
            print(f"Error in batch_scan_with_bboxes: {e}")
            return {}

    def adjust_yolo_bbox_for_paddle(self, yolo_bbox, adjustment_params=None):
        """
        Điều chỉnh YOLO bbox để phù hợp với PaddleOCR detection
        Args:
            yolo_bbox: [x1, y1, x2, y2] từ YOLO
            adjustment_params: Dict chứa các tham số điều chỉnh
        Returns:
            list: [x1, y1, x2, y2] đã được điều chỉnh
        """
        if adjustment_params is None:
            # Default adjustments based on testing (you should calibrate these)
            adjustment_params = {
                'offset_x': 5.0,    # YOLO tends to be slightly offset
                'offset_y': 2.0,    
                'scale_w': 1.1,     # PaddleOCR tends to detect slightly larger regions
                'scale_h': 1.15,
                'padding': 5        # Extra padding for better OCR
            }
        
        x1, y1, x2, y2 = yolo_bbox
        
        # Calculate center and size
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        w = x2 - x1
        h = y2 - y1
        
        # Apply adjustments
        new_cx = cx + adjustment_params.get('offset_x', 0)
        new_cy = cy + adjustment_params.get('offset_y', 0)
        new_w = w * adjustment_params.get('scale_w', 1.0)
        new_h = h * adjustment_params.get('scale_h', 1.0)
        
        # Add padding
        padding = adjustment_params.get('padding', 0)
        new_w += padding * 2
        new_h += padding * 2
        
        # Convert back to bbox
        new_x1 = max(0, int(new_cx - new_w/2))
        new_y1 = max(0, int(new_cy - new_h/2))
        new_x2 = int(new_cx + new_w/2)
        new_y2 = int(new_cy + new_h/2)
        
        return [new_x1, new_y1, new_x2, new_y2]

    def scan_yolo_detections_with_mapping(self, image_path_or_array, yolo_detections, auto_adjust=True):
        """
        Quét OCR trên các detection từ YOLO với tự động mapping bbox
        Args:
            image_path_or_array: Đường dẫn ảnh hoặc numpy array
            yolo_detections: List các detection từ YOLO
            auto_adjust: Có tự động điều chỉnh bbox không
        Returns:
            dict: Kết quả OCR với mapping
        """
        try:
            # Load image
            if isinstance(image_path_or_array, str):
                image = cv2.imread(image_path_or_array)
                if image is None:
                    raise ValueError(f"Cannot load image: {image_path_or_array}")
            else:
                image = image_path_or_array.copy()
            
            results = {}
            
            for i, detection in enumerate(yolo_detections):
                class_name = detection.get('class_name', f'unknown_{i}')
                yolo_bbox = detection.get('bbox', [])
                yolo_confidence = detection.get('confidence', 0.0)
                
                if not yolo_bbox or len(yolo_bbox) != 4:
                    continue
                
                print(f"Processing {class_name}: YOLO bbox {yolo_bbox}")
                
                # Method 1: Direct OCR on YOLO bbox
                direct_result = self.scan_single_bbox(image_path_or_array, yolo_bbox)
                direct_texts = direct_result.get('texts', [])
                
                # Method 2: Adjusted bbox OCR (if auto_adjust enabled)
                adjusted_texts = []
                adjusted_bbox = None
                if auto_adjust:
                    adjusted_bbox = self.adjust_yolo_bbox_for_paddle(yolo_bbox)
                    print(f"  Adjusted bbox: {adjusted_bbox}")
                    
                    adjusted_result = self.scan_single_bbox(image_path_or_array, adjusted_bbox)
                    adjusted_texts = adjusted_result.get('texts', [])
                
                # Method 3: Find closest PaddleOCR detection
                paddle_match = self.find_closest_paddle_detection(image_path_or_array, yolo_bbox)
                
                # Combine and evaluate results
                all_candidates = []
                
                # Add direct results
                for text_result in direct_texts:
                    if isinstance(text_result, dict):
                        all_candidates.append({
                            'text': text_result.get('text', ''),
                            'confidence': text_result.get('confidence', 0.0),
                            'method': 'direct_yolo',
                            'bbox': yolo_bbox
                        })
                    elif isinstance(text_result, str) and text_result.strip():
                        all_candidates.append({
                            'text': text_result.strip(),
                            'confidence': 0.8,
                            'method': 'direct_yolo',
                            'bbox': yolo_bbox
                        })
                
                # Add adjusted results
                for text_result in adjusted_texts:
                    if isinstance(text_result, dict):
                        all_candidates.append({
                            'text': text_result.get('text', ''),
                            'confidence': text_result.get('confidence', 0.0),
                            'method': 'adjusted_yolo',
                            'bbox': adjusted_bbox
                        })
                    elif isinstance(text_result, str) and text_result.strip():
                        all_candidates.append({
                            'text': text_result.strip(),
                            'confidence': 0.8,
                            'method': 'adjusted_yolo',
                            'bbox': adjusted_bbox
                        })
                
                # Add paddle match
                if paddle_match and paddle_match.get('text'):
                    all_candidates.append({
                        'text': paddle_match['text'],
                        'confidence': paddle_match.get('confidence', 0.0),
                        'method': 'paddle_match',
                        'bbox': paddle_match.get('bbox', [])
                    })
                
                # Select best candidate
                best_candidate = self.select_best_ocr_candidate(all_candidates)
                
                results[class_name] = {
                    'yolo_detection': detection,
                    'yolo_bbox': yolo_bbox,
                    'adjusted_bbox': adjusted_bbox,
                    'best_result': best_candidate,
                    'all_candidates': all_candidates,
                    'paddle_match': paddle_match
                }
                
                print(f"  Best result: '{best_candidate.get('text', '')}' via {best_candidate.get('method', 'unknown')}")
            
            return results
            
        except Exception as e:
            print(f"Error in scan_yolo_detections_with_mapping: {e}")
            return {}

    def find_closest_paddle_detection(self, image_path_or_array, yolo_bbox, iou_threshold=0.1):
        """
        Tìm PaddleOCR detection gần nhất với YOLO bbox
        Args:
            image_path_or_array: Đường dẫn ảnh hoặc numpy array
            yolo_bbox: [x1, y1, x2, y2]
            iou_threshold: Ngưỡng IoU tối thiểu
        Returns:
            dict: Thông tin detection gần nhất
        """
        try:
            # Get PaddleOCR detections
            paddle_result = self.extract_text_with_coordinates(image_path_or_array)
            
            if not paddle_result:
                return None
            
            best_match = None
            best_iou = 0.0
            best_distance = float('inf')
            
            yolo_cx = (yolo_bbox[0] + yolo_bbox[2]) / 2
            yolo_cy = (yolo_bbox[1] + yolo_bbox[3]) / 2
            
            for paddle_detection in paddle_result:
                paddle_bbox = paddle_detection.get('bbox', [])
                paddle_text = paddle_detection.get('text', '')
                paddle_conf = paddle_detection.get('confidence', 0.0)
                
                if not paddle_bbox or len(paddle_bbox) != 4:
                    continue
                
                # Calculate IoU
                iou = self.calculate_bbox_iou(yolo_bbox, paddle_bbox)
                
                # Calculate distance between centers
                paddle_cx = (paddle_bbox[0] + paddle_bbox[2]) / 2
                paddle_cy = (paddle_bbox[1] + paddle_bbox[3]) / 2
                distance = ((yolo_cx - paddle_cx)**2 + (yolo_cy - paddle_cy)**2)**0.5
                
                # Update best match based on IoU first, then distance
                if iou > best_iou or (iou == best_iou and distance < best_distance):
                    if iou >= iou_threshold:  # Only consider matches above threshold
                        best_iou = iou
                        best_distance = distance
                        best_match = {
                            'text': paddle_text,
                            'confidence': paddle_conf,
                            'bbox': paddle_bbox,
                            'iou': iou,
                            'distance': distance
                        }
            
            return best_match
            
        except Exception as e:
            print(f"Error finding closest paddle detection: {e}")
            return None

    def calculate_bbox_iou(self, bbox1, bbox2):
        """
        Tính IoU (Intersection over Union) giữa 2 bbox
        """
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # Calculate intersection
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        
        # Calculate union
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0

    def select_best_ocr_candidate(self, candidates):
        """
        Chọn candidate OCR tốt nhất từ danh sách
        Args:
            candidates: List các candidate với 'text', 'confidence', 'method'
        Returns:
            dict: Candidate tốt nhất
        """
        if not candidates:
            return {'text': '', 'confidence': 0.0, 'method': 'none', 'bbox': []}
        
        # Filter out empty texts
        valid_candidates = [c for c in candidates if c.get('text', '').strip()]
        
        if not valid_candidates:
            return {'text': '', 'confidence': 0.0, 'method': 'none', 'bbox': []}
        
        # Priority scoring
        def score_candidate(candidate):
            confidence = candidate.get('confidence', 0.0)
            method = candidate.get('method', '')
            text_length = len(candidate.get('text', ''))
            
            # Method priority weights
            method_weights = {
                'paddle_match': 1.2,    # Prefer PaddleOCR native detection
                'adjusted_yolo': 1.1,   # Prefer adjusted YOLO bbox
                'direct_yolo': 1.0      # Direct YOLO bbox
            }
            
            method_weight = method_weights.get(method, 1.0)
            
            # Combine confidence, method preference, and text length
            score = confidence * method_weight + (text_length * 0.01)
            
            return score
        
        # Score and sort candidates
        scored_candidates = [(score_candidate(c), c) for c in valid_candidates]
        scored_candidates.sort(key=lambda x: x[0], reverse=True)
        
        return scored_candidates[0][1]


def test_bbox_scanning():
    """Test function để demo việc quét OCR với bbox"""
    # Initialize OCR
    ocr = PaddleOCR()
    
    # Test image
    image_path = r"C:\WorkSpace\OCRio\data\test\01HM00013944_img_1_f6b82855.png"
    
    # Example bboxes (you should replace with actual detected bboxes)
    test_bboxes = [
        [100, 100, 400, 150],  # Horizontal text region
        [500, 200, 800, 250],  # Another text region
        [50, 300, 350, 400]    # Larger text region
    ]
    
    print("=== Testing single bbox ===")
    single_result = ocr.scan_single_bbox(image_path, test_bboxes[0])
    print(f"Single bbox result: {single_result}")
    
    print("\n=== Testing multiple bboxes ===")
    multi_results = ocr.scan_image_with_bbox(image_path, test_bboxes, return_coordinates=True)
    for result in multi_results:
        print(f"Region {result['region_index']}: {result['region_bbox']}")
        print(f"  Texts found: {len(result['texts'])}")
        for text in result['texts']:
            print(f"    {text}")
    
    print("\n=== Testing labeled bboxes ===")
    labeled_bboxes = {
        'name': [100, 50, 400, 100],
        'id_number': [500, 150, 800, 200],
        'address': [100, 250, 600, 350]
    }
    
    labeled_results = ocr.batch_scan_with_bboxes(image_path, labeled_bboxes)
    for label, result in labeled_results.items():
        print(f"{label}: '{result['best_text']}'")


if __name__ == "__main__":
    # Test the new bbox scanning functions
    test_bbox_scanning()
    
    print("\n" + "="*50)
    print("Original test code:")
    
    image_path = r"C:\WorkSpace\OCRio\data\test\z6997414752657_cb2a835d921a55cf8be9bb503c4511f2.jpg"
    ocr = PaddleOCR()   
    results = ocr.process_image(image_path, save_output=False)
    print("Kết quả OCR đầy đủ:")    
    for item in results.get("texts", []):
        print(item)