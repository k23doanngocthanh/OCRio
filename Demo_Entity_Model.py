# Author: Đoàn Ngọc Thành
"""
Demo sử dụng Document Entity Model

Ví dụ cách sử dụng hệ thống quản lý entity model cho các loại giấy tờ
"""
import sys
import os
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'devhub', 'plugins'))

from devhub.plugins.vietnam_id_card_model import DocumentRegistry, DocumentType, CardSide


def demo_document_registry():
    """Demo các chức năng của DocumentRegistry"""
    
    print("=== DEMO DOCUMENT ENTITY MODEL ===\n")
    
    # 1. Xem tổng quan hệ thống
    print("1. Thông tin tổng quan:")
    info = DocumentRegistry.get_document_info()
    print(f"   Tổng số loại giấy tờ: {info['total_documents']}")
    print(f"   Số categories: {len(info['categories'])}")
    for category, details in info['categories'].items():
        print(f"   - {category}: {details['count']} loại ({', '.join(details['document_ids'])})")
    
    print("\n" + "="*50)
    
    # 2. Lấy các loại ID Card
    print("\n2. Danh sách ID Cards:")
    id_cards = DocumentRegistry.get_documents_by_category(DocumentType.ID_CARD)
    for doc in id_cards:
        print(f"   - {doc.id}: {doc.name}")
        print(f"     Hiệu lực: {doc.start_of_validity or 'Không rõ'} → {doc.end_of_validity or 'Vô thời hạn'}")
        print(f"     Còn hiệu lực: {'Có' if doc.is_valid_date_range() else 'Không'}")
    
    print("\n" + "="*50)
    
    # 3. Lấy thông tin chi tiết một loại giấy tờ
    print("\n3. Chi tiết Căn Cước Gắn Chip:")
    cccd_chip = DocumentRegistry.get_document("ID04")
    if cccd_chip:
        print(f"   ID: {cccd_chip.id}")
        print(f"   Tên: {cccd_chip.name}")
        print(f"   Mô tả: {cccd_chip.description}")
        print(f"   Category: {cccd_chip.category}")
        print(f"   Trường có: {', '.join(cccd_chip.identification_features_present)}")
        print(f"   Trường không có: {', '.join(cccd_chip.identification_features_absent)}")
        
        print(f"\n   Vùng OCR:")
        for field, region in cccd_chip.get_ocr_regions().items():
            print(f"     - {field}: bbox={region['bbox']}, required={region['required']}")
    
    print("\n" + "="*50)
    
    # 4. Test nhận diện loại giấy tờ
    print("\n4. Test nhận diện loại giấy tờ:")
    
    # Giả lập dữ liệu OCR từ CCCD gắn chip
    test_data_cccd = {
        "id_number": "123456789012",
        "full_name": "NGUYỄN VĂN A",
        "date_of_birth": "01/01/1990",
        "place_of_residence": "Hà Nội",
        "qr_code": "QR123456789"
    }
    
    identified_doc = DocumentRegistry.identify_document_type(test_data_cccd)
    if identified_doc:
        print(f"   Dữ liệu CCCD → Nhận diện: {identified_doc.id} - {identified_doc.name}")
    
    # Giả lập dữ liệu OCR từ passport
    test_data_passport = {
        "passport_number": "A1234567",
        "full_name": "NGUYEN VAN A",
        "nationality": "VIET NAM",
        "mrz_line1": "P<VNMNGUYEN<<VAN<<A<<<<<<<<<<<<<<<<<<<<<",
        "mrz_line2": "A12345671VNM9001011M3012312<<<<<<<<<<<<<<06"
    }
    
    identified_doc = DocumentRegistry.identify_document_type(test_data_passport)
    if identified_doc:
        print(f"   Dữ liệu Passport → Nhận diện: {identified_doc.id} - {identified_doc.name}")
    
    print("\n" + "="*50)
    
    # 5. Lấy chỉ các giấy tờ còn hiệu lực
    print("\n5. Giấy tờ còn hiệu lực hiện tại:")
    valid_docs = DocumentRegistry.get_valid_documents()
    for doc in valid_docs:
        print(f"   - {doc.id}: {doc.name}")
    
    print("\n" + "="*50)
    
    # 6. Demo sử dụng với OCR regions
    print("\n6. Demo OCR regions cho CMND 9 số:")
    cmnd9 = DocumentRegistry.get_document("ID01")
    if cmnd9:
        regions = cmnd9.get_ocr_regions()
        print(f"   Tổng số vùng OCR: {len(regions)}")
        for field, region in regions.items():
            bbox = region['bbox']
            print(f"   - {field}: [{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}] - Required: {region['required']}")
    
    print("\n=== DEMO HOÀN THÀNH ===")


if __name__ == "__main__":
    demo_document_registry()
