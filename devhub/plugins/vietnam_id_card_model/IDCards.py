# Author: Đoàn Ngọc Thành
from .BaseDocument import BaseDocument
from typing import Dict, List


class IDCard(BaseDocument):
    """Base class cho tất cả các loại thẻ căn cước/CMND"""
    
    def __init__(self):
        super().__init__()
        self.category = "id_card"
        self.common_features = [
            "id_number",
            "full_name", 
            "sex",
            "nationality",
            "date_of_birth",
            "place_of_origin",
            "date_of_issue",
            "portrait"
        ]
        
    def validate_document(self, extracted_data: Dict) -> bool:
        """Validate dữ liệu có phải ID card không"""
        required_fields = ["id_number", "full_name", "date_of_birth"]
        return all(field in extracted_data and extracted_data[field] for field in required_fields)


class CMND9So(IDCard):
    """Chứng Minh Nhân Dân 9 Số"""
    
    def __init__(self):
        super().__init__()
        self.id = "ID01"
        self.name = "Chứng Minh Nhân Dân 9 Số"
        self.description = "Loại CMND truyền thống, từng được cấp cho công dân từ trước 2012"
        self.end_of_validity = "2024-12-31"
        self.identification_features_present = self.common_features.copy()
        self.identification_features_absent = ["qr_code", "chip", "barcode", "mrz"]
        
        # Định nghĩa vùng OCR cho CMND 9 số
        self.ocr_regions = {
            "id_number": {
                "bbox": [50, 100, 300, 130],
                "pattern": r"^\d{9}$",
                "required": True
            },
            "full_name": {
                "bbox": [50, 140, 400, 170],
                "pattern": r"^[A-ZÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴĐ\s]+$",
                "required": True
            },
            "date_of_birth": {
                "bbox": [50, 180, 200, 210],
                "pattern": r"^\d{2}\/\d{2}\/\d{4}$",
                "required": True
            }
        }
    
    def get_ocr_regions(self) -> Dict[str, Dict]:
        return self.ocr_regions


class CMND12So(IDCard):
    """Chứng Minh Nhân Dân 12 Số"""
    
    def __init__(self):
        super().__init__()
        self.id = "ID02"
        self.name = "Chứng Minh Nhân Dân 12 Số"
        self.description = "Được áp dụng từ năm 2012 thay cho CMND 9 số"
        self.start_of_validity = "2012-01-01"
        self.end_of_validity = "2024-12-31"
        self.identification_features_present = self.common_features + ["barcode"]
        self.identification_features_absent = ["qr_code", "chip", "mrz"]
        
        self.ocr_regions = {
            "id_number": {
                "bbox": [60, 110, 320, 140],
                "pattern": r"^\d{12}$",
                "required": True
            },
            "full_name": {
                "bbox": [60, 150, 420, 180],
                "pattern": r"^[A-ZÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴĐ\s]+$",
                "required": True
            },
            "date_of_birth": {
                "bbox": [60, 190, 220, 220],
                "pattern": r"^\d{2}\/\d{2}\/\d{4}$",
                "required": True
            }
        }
    
    def get_ocr_regions(self) -> Dict[str, Dict]:
        return self.ocr_regions


class CanCuocMaVach(IDCard):
    """Căn Cước Công Dân Mã Vạch"""
    
    def __init__(self):
        super().__init__()
        self.id = "ID03"
        self.name = "Căn Cước Công Dân Mã Vạch"
        self.description = "Loại thẻ được cấp từ năm 2016, dùng thay cho CMND 12 số"
        self.start_of_validity = "2016-01-01"
        self.end_of_validity = "2024-12-31"
        self.identification_features_present = self.common_features + ["barcode", "place_of_residence"]
        self.identification_features_absent = ["chip", "mrz"]
        
        self.ocr_regions = {
            "id_number": {
                "bbox": [70, 120, 340, 150],
                "pattern": r"^\d{12}$",
                "required": True
            },
            "full_name": {
                "bbox": [70, 160, 440, 190],
                "pattern": r"^[A-ZÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴĐ\s]+$",
                "required": True
            },
            "date_of_birth": {
                "bbox": [70, 200, 240, 230],
                "pattern": r"^\d{2}\/\d{2}\/\d{4}$",
                "required": True
            },
            "place_of_residence": {
                "bbox": [70, 280, 440, 340],
                "pattern": r"^.+$",
                "required": False
            }
        }
    
    def get_ocr_regions(self) -> Dict[str, Dict]:
        return self.ocr_regions


class CanCuocGanChip(IDCard):
    """Căn Cước Công Dân Gắn Chip"""
    
    def __init__(self):
        super().__init__()
        self.id = "ID04"
        self.name = "Căn Cước Công Dân Gắn Chip"
        self.description = "Được áp dụng chính thức từ năm 2021, thẻ gắn chip"
        self.start_of_validity = "2021-01-01"
        self.identification_features_present = self.common_features + ["chip", "qr_code", "place_of_residence"]
        self.identification_features_absent = ["mrz"]
        
        self.ocr_regions = {
            "id_number": {
                "bbox": [80, 130, 350, 160],
                "pattern": r"^\d{12}$",
                "required": True
            },
            "full_name": {
                "bbox": [80, 170, 450, 200],
                "pattern": r"^[A-ZÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴĐ\s]+$",
                "required": True
            },
            "date_of_birth": {
                "bbox": [80, 210, 250, 240],
                "pattern": r"^\d{2}\/\d{2}\/\d{4}$",
                "required": True
            },
            "place_of_residence": {
                "bbox": [80, 290, 450, 350],
                "pattern": r"^.+$",
                "required": False
            },
            "qr_code": {
                "bbox": [400, 400, 500, 500],
                "pattern": r"^.+$",
                "required": False
            }
        }
    
    def get_ocr_regions(self) -> Dict[str, Dict]:
        return self.ocr_regions


class TheCanCuoc(IDCard):
    """Thẻ Căn Cước (Luật Căn cước 2023)"""
    
    def __init__(self):
        super().__init__()
        self.id = "ID05"
        self.name = "Thẻ Căn Cước"
        self.description = "Loại thẻ mới theo Luật Căn cước 2023, có hiệu lực từ 01/7/2024"
        self.start_of_validity = "2024-07-01"
        self.identification_features_present = self.common_features + ["chip", "qr_code", "place_of_residence", "digital_signature"]
        self.identification_features_absent = ["mrz"]
        
        self.ocr_regions = {
            "id_number": {
                "bbox": [90, 140, 360, 170],
                "pattern": r"^\d{12}$",
                "required": True
            },
            "full_name": {
                "bbox": [90, 180, 460, 210],
                "pattern": r"^[A-ZÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴĐ\s]+$",
                "required": True
            },
            "date_of_birth": {
                "bbox": [90, 220, 260, 250],
                "pattern": r"^\d{2}\/\d{2}\/\d{4}$",
                "required": True
            },
            "place_of_residence": {
                "bbox": [90, 300, 460, 360],
                "pattern": r"^.+$",
                "required": False
            },
            "qr_code": {
                "bbox": [420, 420, 520, 520],
                "pattern": r"^.+$",
                "required": False
            }
        }
    
    def get_ocr_regions(self) -> Dict[str, Dict]:
        return self.ocr_regions
