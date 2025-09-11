# Author: Đoàn Ngọc Thành
from typing import Dict, List, Type, Optional
from .BaseDocument import BaseDocument
from .IDCards import CMND9So, CMND12So, CanCuocMaVach, CanCuocGanChip, TheCanCuoc
from .OtherDocuments import VietnamPassport, VietnamDriverLicense


class DocumentType:
    """Constants cho các loại giấy tờ"""
    ID_CARD = "id_card"
    PASSPORT = "passport"
    DRIVER_LICENSE = "driver_license"
    UNKNOWN = "unknown"
    ANY = "any"
    ALL = [ID_CARD, PASSPORT, DRIVER_LICENSE, UNKNOWN, ANY]


class CardSide:
    """Constants cho mặt thẻ"""
    FRONT = "front"
    BACK = "back"
    BOTH = "both"
    UNKNOWN = "unknown"
    ANY = "any"
    ALL = [FRONT, BACK, BOTH, UNKNOWN, ANY]


class DocumentRegistry:
    """Registry quản lý tất cả các loại giấy tờ"""
    
    _documents: Dict[str, Type[BaseDocument]] = {}
    _categories: Dict[str, List[str]] = {}
    
    @classmethod
    def register_document(cls, document_class: Type[BaseDocument]):
        """Đăng ký một loại giấy tờ mới"""
        doc_instance = document_class()
        cls._documents[doc_instance.id] = document_class
        
        # Thêm vào category
        category = doc_instance.category
        if category not in cls._categories:
            cls._categories[category] = []
        cls._categories[category].append(doc_instance.id)
    
    @classmethod
    def get_document(cls, document_id: str) -> Optional[BaseDocument]:
        """Lấy instance của một loại giấy tờ"""
        if document_id in cls._documents:
            return cls._documents[document_id]()
        return None
    
    @classmethod
    def get_documents_by_category(cls, category: str) -> List[BaseDocument]:
        """Lấy tất cả giấy tờ thuộc một category"""
        if category not in cls._categories:
            return []
        
        documents = []
        for doc_id in cls._categories[category]:
            doc = cls.get_document(doc_id)
            if doc:
                documents.append(doc)
        return documents
    
    @classmethod
    def get_all_documents(cls) -> List[BaseDocument]:
        """Lấy tất cả giấy tờ đã đăng ký"""
        documents = []
        for doc_class in cls._documents.values():
            documents.append(doc_class())
        return documents
    
    @classmethod
    def get_valid_documents(cls, check_date: str = None) -> List[BaseDocument]:
        """Lấy tất cả giấy tờ còn hiệu lực"""
        documents = []
        for doc in cls.get_all_documents():
            if doc.is_valid_date_range(check_date):
                documents.append(doc)
        return documents
    
    @classmethod
    def identify_document_type(cls, extracted_data: Dict) -> Optional[BaseDocument]:
        """Tự động nhận diện loại giấy tờ từ dữ liệu đã extract"""
        best_match = None
        best_score = 0
        
        for doc in cls.get_valid_documents():
            if doc.validate_document(extracted_data):
                # Tính điểm dựa trên số trường khớp
                score = 0
                for field in doc.get_required_fields():
                    if field in extracted_data and extracted_data[field]:
                        score += 1
                
                if score > best_score:
                    best_score = score
                    best_match = doc
        
        return best_match
    
    @classmethod
    def get_categories(cls) -> List[str]:
        """Lấy danh sách tất cả categories"""
        return list(cls._categories.keys())
    
    @classmethod
    def get_document_info(cls) -> Dict:
        """Lấy thông tin tổng quan về tất cả giấy tờ"""
        info = {
            'total_documents': len(cls._documents),
            'categories': {},
            'documents': {}
        }
        
        for category, doc_ids in cls._categories.items():
            info['categories'][category] = {
                'count': len(doc_ids),
                'document_ids': doc_ids
            }
        
        for doc_id, doc_class in cls._documents.items():
            doc_instance = doc_class()
            info['documents'][doc_id] = doc_instance.to_dict()
        
        return info


# Đăng ký tất cả các loại giấy tờ
DocumentRegistry.register_document(CMND9So)
DocumentRegistry.register_document(CMND12So)
DocumentRegistry.register_document(CanCuocMaVach)
DocumentRegistry.register_document(CanCuocGanChip)
DocumentRegistry.register_document(TheCanCuoc)
DocumentRegistry.register_document(VietnamPassport)
DocumentRegistry.register_document(VietnamDriverLicense)


# Export classes và functions chính
__all__ = [
    'BaseDocument',
    'DocumentType',
    'CardSide', 
    'DocumentRegistry',
    'CMND9So',
    'CMND12So',
    'CanCuocMaVach',
    'CanCuocGanChip',
    'TheCanCuoc',
    'VietnamPassport',
    'VietnamDriverLicense'
]
