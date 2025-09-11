# Author: Đoàn Ngọc Thành
from abc import ABC, abstractmethod
from typing import List, Dict, Optional
from datetime import datetime


class BaseDocument(ABC):
    """Base class cho tất cả các loại giấy tờ"""
    
    def __init__(self):
        self.id: str = ""
        self.name: str = ""
        self.description: str = ""
        self.category: str = ""  # id_card, passport, driver_license, etc.
        self.start_of_validity: Optional[str] = None
        self.end_of_validity: Optional[str] = None
        self.image_template_front: str = ""
        self.image_template_back: str = ""
        self.path_yolo_model_detection: str = ""
        self.path_yolo_model_ocr: str = ""
        self.identification_features_present: List[str] = []
        self.identification_features_absent: List[str] = []
        self.ocr_regions: Dict[str, Dict] = {}  # Vùng OCR cho từng trường
        
    @abstractmethod
    def get_ocr_regions(self) -> Dict[str, Dict]:
        """Trả về các vùng OCR cần thiết"""
        pass
    
    @abstractmethod
    def validate_document(self, extracted_data: Dict) -> bool:
        """Validate dữ liệu đã extract có đúng với loại giấy tờ không"""
        pass
    
    def is_valid_date_range(self, check_date: str = None) -> bool:
        """Kiểm tra xem giấy tờ có còn hiệu lực không"""
        if check_date is None:
            check_date = datetime.now().strftime("%Y-%m-%d")
        
        if self.start_of_validity and check_date < self.start_of_validity:
            return False
        if self.end_of_validity and check_date > self.end_of_validity:
            return False
        return True
    
    def get_required_fields(self) -> List[str]:
        """Trả về danh sách trường bắt buộc"""
        return self.identification_features_present
    
    def to_dict(self) -> Dict:
        """Convert object thành dictionary"""
        return {
            'id': self.id,
            'name': self.name,
            'description': self.description,
            'category': self.category,
            'start_of_validity': self.start_of_validity,
            'end_of_validity': self.end_of_validity,
            'features_present': self.identification_features_present,
            'features_absent': self.identification_features_absent,
            'is_valid': self.is_valid_date_range()
        }
