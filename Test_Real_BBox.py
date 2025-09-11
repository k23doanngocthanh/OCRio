#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from Test2 import PaddleOCR

def test_real_bbox():
    """Test với bbox từ kết quả OCR thực sự"""
    ocr_instance = PaddleOCR()
    test_image_path = "C:/WorkSpace/OCRio/data/test/01HM00013944_img_1_f6b82855.png"
    
    print("=== Testing with real text bboxes ===")
    
    # DOAN THI HANH ở bbox [692.0, 952.0, 796.0, 1559.0]
    print("\n1. Testing name bbox:")
    name_bbox = [692, 952, 796, 1559]
    name_result = ocr_instance.scan_image_with_bbox(
        test_image_path, 
        name_bbox,
        return_coordinates=True
    )
    print(f"Name bbox {name_bbox} result:")
    for text in name_result[0]['texts'] if name_result else []:
        print(f"  Found: '{text.get('text', '')}' (conf: {text.get('confidence', 0):.3f})")
    
    # S6/No.031195010685 ở bbox [857.0, 952.0, 969.0, 1836.0]
    print("\n2. Testing ID bbox:")
    id_bbox = [857, 952, 969, 1836]
    id_result = ocr_instance.scan_image_with_bbox(
        test_image_path,
        id_bbox,
        return_coordinates=True
    )
    print(f"ID bbox {id_bbox} result:")
    for text in id_result[0]['texts'] if id_result else []:
        print(f"  Found: '{text.get('text', '')}' (conf: {text.get('confidence', 0):.3f})")
    
    # CONG HOA XA HOI CHU NGHIA VIET NAM ở bbox [1317.0, 935.0, 1427.0, 1892.0]
    print("\n3. Testing title bbox:")
    title_bbox = [1317, 935, 1427, 1892]
    title_result = ocr_instance.scan_image_with_bbox(
        test_image_path,
        title_bbox,
        return_coordinates=True
    )
    print(f"Title bbox {title_bbox} result:")
    for text in title_result[0]['texts'] if title_result else []:
        print(f"  Found: '{text.get('text', '')}' (conf: {text.get('confidence', 0):.3f})")
    
    # Test với bbox rộng hơn để bao gồm nhiều text
    print("\n4. Testing large bbox (multiple texts):")
    large_bbox = [600, 900, 1000, 1600]  # Bao gồm nhiều text regions
    large_result = ocr_instance.scan_image_with_bbox(
        test_image_path,
        large_bbox,
        return_coordinates=True
    )
    print(f"Large bbox {large_bbox} result:")
    for text in large_result[0]['texts'] if large_result else []:
        print(f"  Found: '{text.get('text', '')}' (conf: {text.get('confidence', 0):.3f})")

if __name__ == "__main__":
    test_real_bbox()
