# Author: Đoàn Ngọc Thành
"""
OCR Service với Entity Model Integration

Service tích hợp OCR với hệ thống entity model để tự động nhận diện và xử lý các loại giấy tờ
"""
import sys
import os
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'devhub', 'plugins'))

from vietnam_id_card_model import DocumentRegistry, DocumentType, BaseDocument
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np


class SmartOCRService:
    """Service OCR thông minh với entity model"""
    
    def __init__(self, ocr_engine):
        """
        Args:
            ocr_engine: Instance của PaddleOCR hoặc engine OCR khác
        """
        self.ocr_engine = ocr_engine
        self.document_registry = DocumentRegistry
    
    def scan_document_with_auto_detection(self, image_path_or_array) -> Dict:
        """
        Quét giấy tờ với tự động nhận diện loại
        
        Args:
            image_path_or_array: Đường dẫn ảnh hoặc numpy array
            
        Returns:
            Dict chứa kết quả OCR và thông tin loại giấy tờ
        """
        try:
            # 1. OCR toàn bộ ảnh để lấy dữ liệu thô
            if hasattr(self.ocr_engine, 'extract_text_with_confidence_v2'):
                raw_ocr_results = self.ocr_engine.extract_text_with_confidence_v2(image_path_or_array)
            else:
                # Fallback method
                raw_ocr_results = self._extract_raw_text(image_path_or_array)
            
            # 2. Chuyển đổi kết quả OCR thành dictionary
            extracted_data = self._parse_ocr_results(raw_ocr_results)
            
            # 3. Tự động nhận diện loại giấy tờ
            identified_document = self.document_registry.identify_document_type(extracted_data)
            
            if not identified_document:
                return {
                    'success': False,
                    'error': 'Không thể nhận diện loại giấy tờ',
                    'raw_data': extracted_data,
                    'document_type': 'unknown'
                }
            
            # 4. Quét lại với vùng OCR chính xác cho loại giấy tờ đã nhận diện
            structured_data = self._scan_with_regions(image_path_or_array, identified_document)
            
            return {
                'success': True,
                'document_type': identified_document.id,
                'document_name': identified_document.name,
                'document_category': identified_document.category,
                'structured_data': structured_data,
                'raw_data': extracted_data,
                'confidence_score': self._calculate_confidence(structured_data, identified_document)
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'Lỗi xử lý: {str(e)}',
                'document_type': 'error'
            }
    
    def scan_document_by_type(self, image_path_or_array, document_id: str) -> Dict:
        """
        Quét giấy tờ với loại đã biết trước
        
        Args:
            image_path_or_array: Đường dẫn ảnh hoặc numpy array
            document_id: ID của loại giấy tờ (VD: "ID04", "PP01")
            
        Returns:
            Dict chứa kết quả OCR có cấu trúc
        """
        try:
            document = self.document_registry.get_document(document_id)
            if not document:
                return {
                    'success': False,
                    'error': f'Không tìm thấy loại giấy tờ: {document_id}'
                }
            
            structured_data = self._scan_with_regions(image_path_or_array, document)
            
            return {
                'success': True,
                'document_type': document.id,
                'document_name': document.name,
                'document_category': document.category,
                'structured_data': structured_data,
                'confidence_score': self._calculate_confidence(structured_data, document)
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'Lỗi xử lý: {str(e)}'
            }
    
    def scan_multiple_regions(self, image_path_or_array, bbox_list: List, auto_detect: bool = True) -> Dict:
        """
        Quét nhiều vùng trong ảnh, mỗi vùng có thể là loại giấy tờ khác nhau
        
        Args:
            image_path_or_array: Đường dẫn ảnh hoặc numpy array
            bbox_list: Danh sách bbox [[x1, y1, x2, y2], ...]
            auto_detect: Có tự động nhận diện loại không
            
        Returns:
            Dict chứa kết quả của từng vùng
        """
        results = []
        
        # Load image
        if isinstance(image_path_or_array, str):
            image = cv2.imread(image_path_or_array)
        else:
            image = image_path_or_array.copy()
        
        for i, bbox in enumerate(bbox_list):
            try:
                x1, y1, x2, y2 = [int(coord) for coord in bbox]
                cropped_region = image[y1:y2, x1:x2]
                
                if auto_detect:
                    region_result = self.scan_document_with_auto_detection(cropped_region)
                else:
                    # Chỉ OCR cơ bản
                    if hasattr(self.ocr_engine, 'extract_text_with_confidence_v2'):
                        texts = self.ocr_engine.extract_text_with_confidence_v2(cropped_region)
                    else:
                        texts = self._extract_raw_text(cropped_region)
                    
                    region_result = {
                        'success': True,
                        'document_type': 'unknown',
                        'texts': texts
                    }
                
                region_result['region_index'] = i
                region_result['region_bbox'] = bbox
                results.append(region_result)
                
            except Exception as e:
                results.append({
                    'success': False,
                    'error': str(e),
                    'region_index': i,
                    'region_bbox': bbox
                })
        
        return {
            'total_regions': len(bbox_list),
            'results': results,
            'success_count': sum(1 for r in results if r.get('success', False))
        }
    
    def _scan_with_regions(self, image_path_or_array, document: BaseDocument) -> Dict:
        """Quét ảnh với các vùng OCR đã định nghĩa cho loại giấy tờ"""
        ocr_regions = document.get_ocr_regions()
        structured_data = {}
        
        for field_name, region_config in ocr_regions.items():
            try:
                bbox = region_config['bbox']
                is_required = region_config.get('required', False)
                
                # Sử dụng OCR engine để quét vùng cụ thể
                if hasattr(self.ocr_engine, 'scan_single_bbox'):
                    field_result = self.ocr_engine.scan_single_bbox(image_path_or_array, bbox)
                else:
                    # Fallback: crop và OCR
                    field_result = self._scan_bbox_fallback(image_path_or_array, bbox)
                
                if field_result and len(field_result) > 0:
                    if isinstance(field_result[0], dict):
                        structured_data[field_name] = field_result[0].get('text', '')
                    else:
                        structured_data[field_name] = str(field_result[0])
                else:
                    structured_data[field_name] = ''
                
                # Validate pattern nếu có
                if 'pattern' in region_config and structured_data[field_name]:
                    import re
                    if not re.match(region_config['pattern'], structured_data[field_name]):
                        structured_data[field_name + '_pattern_valid'] = False
                    else:
                        structured_data[field_name + '_pattern_valid'] = True
                
            except Exception as e:
                structured_data[field_name] = ''
                structured_data[field_name + '_error'] = str(e)
        
        return structured_data
    
    def _scan_bbox_fallback(self, image_path_or_array, bbox: List) -> List:
        """Fallback method để quét bbox khi không có scan_single_bbox"""
        try:
            if isinstance(image_path_or_array, str):
                image = cv2.imread(image_path_or_array)
            else:
                image = image_path_or_array.copy()
            
            x1, y1, x2, y2 = bbox
            cropped = image[y1:y2, x1:x2]
            
            if hasattr(self.ocr_engine, 'extract_text_with_confidence_v2'):
                return self.ocr_engine.extract_text_with_confidence_v2(cropped)
            else:
                return self._extract_raw_text(cropped)
        except:
            return []
    
    def _extract_raw_text(self, image_path_or_array) -> List:
        """Fallback method để extract text cơ bản"""
        # Implement basic OCR extraction here
        # This is a placeholder - replace with actual OCR implementation
        return []
    
    def _parse_ocr_results(self, ocr_results: List) -> Dict:
        """Chuyển đổi kết quả OCR thành dictionary để nhận diện"""
        parsed_data = {}
        
        for result in ocr_results:
            if isinstance(result, dict):
                text = result.get('text', '').strip()
            else:
                text = str(result).strip()
            
            if not text:
                continue
            
            # Phân tích text để xác định trường
            text_lower = text.lower()
            
            # Nhận diện số ID/CMND/CCCD
            if self._is_id_number(text):
                if len(text) == 9:
                    parsed_data['id_number'] = text
                    parsed_data['id_type'] = 'cmnd_9'
                elif len(text) == 12:
                    parsed_data['id_number'] = text  
                    parsed_data['id_type'] = 'cmnd_12_or_cccd'
            
            # Nhận diện ngày sinh
            elif self._is_date(text):
                parsed_data['date_of_birth'] = text
            
            # Nhận diện giới tính
            elif text_lower in ['nam', 'nữ', 'male', 'female', 'nam/male', 'nữ/female']:
                parsed_data['sex'] = text
            
            # Nhận diện quốc tịch
            elif 'việt nam' in text_lower or 'viet nam' in text_lower:
                parsed_data['nationality'] = text
            
            # Nhận diện số passport
            elif self._is_passport_number(text):
                parsed_data['passport_number'] = text
            
            # Nhận diện MRZ
            elif text.startswith('P<VNM') or (len(text) > 40 and '<' in text):
                if 'mrz_line1' not in parsed_data:
                    parsed_data['mrz_line1'] = text
                else:
                    parsed_data['mrz_line2'] = text
        
        return parsed_data
    
    def _is_id_number(self, text: str) -> bool:
        """Kiểm tra có phải số ID không"""
        return text.isdigit() and len(text) in [9, 12]
    
    def _is_date(self, text: str) -> bool:
        """Kiểm tra có phải ngày tháng không"""
        import re
        patterns = [
            r'^\d{2}\/\d{2}\/\d{4}$',
            r'^\d{2}-\d{2}-\d{4}$',
            r'^\d{2}\s[A-Z]{3}\s\d{4}$'
        ]
        return any(re.match(pattern, text) for pattern in patterns)
    
    def _is_passport_number(self, text: str) -> bool:
        """Kiểm tra có phải số passport không"""
        import re
        return bool(re.match(r'^[A-Z]{1}\d{7}$', text))
    
    def _calculate_confidence(self, structured_data: Dict, document: BaseDocument) -> float:
        """Tính confidence score cho kết quả"""
        required_fields = [field for field, config in document.get_ocr_regions().items() 
                          if config.get('required', False)]
        
        if not required_fields:
            return 1.0
        
        filled_required = sum(1 for field in required_fields 
                            if structured_data.get(field, '').strip())
        
        return filled_required / len(required_fields)
    
    def get_supported_documents(self) -> Dict:
        """Lấy danh sách tất cả loại giấy tờ được hỗ trợ"""
        return self.document_registry.get_document_info()
    
    def validate_document_data(self, data: Dict, document_id: str) -> Dict:
        """Validate dữ liệu theo loại giấy tờ"""
        document = self.document_registry.get_document(document_id)
        if not document:
            return {'valid': False, 'error': 'Loại giấy tờ không hỗ trợ'}
        
        is_valid = document.validate_document(data)
        missing_fields = []
        
        for field in document.get_required_fields():
            if field not in data or not data[field]:
                missing_fields.append(field)
        
        return {
            'valid': is_valid and len(missing_fields) == 0,
            'missing_fields': missing_fields,
            'confidence': self._calculate_confidence(data, document)
        }
