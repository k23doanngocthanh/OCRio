# Author: Đoàn Ngọc Thành
from .BaseDocument import BaseDocument
from typing import Dict, List


class Passport(BaseDocument):
    """Base class cho Passport"""
    
    def __init__(self):
        super().__init__()
        self.category = "passport"
        self.identification_features_present = [
            "passport_number",
            "full_name",
            "nationality", 
            "date_of_birth",
            "place_of_birth",
            "sex",
            "date_of_issue",
            "date_of_expiry",
            "issuing_authority",
            "mrz_line1",
            "mrz_line2",
            "avatar_image"
        ]
        self.identification_features_absent = ["chip", "qr_code", "barcode"]
        
    def validate_document(self, extracted_data: Dict) -> bool:
        """Validate dữ liệu có phải passport không"""
        required_fields = ["passport_number", "full_name", "mrz_line1", "mrz_line2"]
        return all(field in extracted_data and extracted_data[field] for field in required_fields)


class VietnamPassport(Passport):
    """Hộ chiếu Việt Nam"""
    
    def __init__(self):
        super().__init__()
        self.id = "PP01"
        self.name = "Hộ Chiếu Việt Nam"
        self.description = "Hộ chiếu phổ thông của công dân Việt Nam"
        
        self.ocr_regions = {
            "passport_number": {
                "bbox": [100, 80, 300, 110],
                "pattern": r"^[A-Z]{1}\d{7}$",
                "required": True
            },
            "full_name": {
                "bbox": [100, 150, 400, 180],
                "pattern": r"^[A-Z\s]+$",
                "required": True
            },
            "nationality": {
                "bbox": [100, 190, 200, 220],
                "pattern": r"^VIET NAM$",
                "required": True
            },
            "date_of_birth": {
                "bbox": [100, 230, 250, 260],
                "pattern": r"^\d{2}\s[A-Z]{3}\s\d{4}$",
                "required": True
            },
            "mrz_line1": {
                "bbox": [50, 400, 450, 430],
                "pattern": r"^P<VNM[A-Z0-9<]{41}$",
                "required": True
            },
            "mrz_line2": {
                "bbox": [50, 430, 450, 460],
                "pattern": r"^[A-Z0-9<]{44}$",
                "required": True
            }
        }
    
    def get_ocr_regions(self) -> Dict[str, Dict]:
        return self.ocr_regions


class DriverLicense(BaseDocument):
    """Base class cho Bằng lái xe"""
    
    def __init__(self):
        super().__init__()
        self.category = "driver_license"
        self.identification_features_present = [
            "license_number",
            "full_name",
            "date_of_birth",
            "license_class",
            "date_of_issue",
            "date_of_expiry",
            "issuing_authority",
            "avatar_image"
        ]
        self.identification_features_absent = ["chip", "mrz"]
        
    def validate_document(self, extracted_data: Dict) -> bool:
        """Validate dữ liệu có phải bằng lái xe không"""
        required_fields = ["license_number", "full_name", "license_class"]
        return all(field in extracted_data and extracted_data[field] for field in required_fields)


class VietnamDriverLicense(DriverLicense):
    """Bằng lái xe Việt Nam"""
    
    def __init__(self):
        super().__init__()
        self.id = "DL01"
        self.name = "Bằng Lái Xe Việt Nam"
        self.description = "Giấy phép lái xe của Việt Nam"
        self.identification_features_present += ["barcode"]
        
        self.ocr_regions = {
            "license_number": {
                "bbox": [80, 100, 280, 130],
                "pattern": r"^\d{12}$",
                "required": True
            },
            "full_name": {
                "bbox": [80, 140, 380, 170],
                "pattern": r"^[A-ZÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴĐ\s]+$",
                "required": True
            },
            "date_of_birth": {
                "bbox": [80, 180, 230, 210],
                "pattern": r"^\d{2}\/\d{2}\/\d{4}$",
                "required": True
            },
            "license_class": {
                "bbox": [80, 220, 180, 250],
                "pattern": r"^[A-F0-9,\s]+$",
                "required": True
            }
        }
    
    def get_ocr_regions(self) -> Dict[str, Dict]:
        return self.ocr_regions
