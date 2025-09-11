# Author: Đoàn Ngọc Thành
"""
Demo Filter Strategies cho YOLO Detection
Kiểm tra các strategy khác nhau để lấy kết quả tốt nhất
"""
import sys
import os
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'devhub', 'plugins', 'service'))

from YOLODetector import YOLODetector
import cv2


def test_filter_strategies():
    """Test các filter strategies khác nhau"""
    
    print("=== DEMO FILTER STRATEGIES ===\n")
    
    # Initialize YOLO detector
    detector = YOLODetector(
        model_path=r"C:\WorkSpace\OCRio\data\share\models\pt\ocr\OCR_QR_CCCD.pt", 
        conf_threshold=0.1,
        iou_threshold=0.3
    )
    
    image_path = r"C:\WorkSpace\OCRio\data\test\base_cccd_qr.jpg"
    
    if not os.path.exists(image_path):
        print(f"❌ Không tìm thấy file test: {image_path}")
        return
    
    print(f"📸 Test image: {image_path}")
    
    # Test các strategies
    strategies = [
        ('none', 'Không filter - tất cả detections'),
        ('best_per_class', 'Tốt nhất cho mỗi class'),
        ('best_per_location', 'Tốt nhất cho mỗi vị trí'),
        ('best_per_class_and_location', 'Tốt nhất cho mỗi class tại mỗi vị trí')
    ]
    
    results = {}
    
    for strategy, description in strategies:
        print(f"\n{'='*50}")
        print(f"🔍 Strategy: {strategy}")
        print(f"📋 Mô tả: {description}")
        print("="*50)
        
        get_best = strategy != 'none'
        
        result = detector.detect(
            image_path,
            get_best_only=get_best,
            enhance=True,
            filter_strategy=strategy,
            return_images=False
        )
        
        results[strategy] = result
        
        print(f"📊 Kết quả: {len(result['detections'])} detections")
        
        if result['detections']:
            print("   Danh sách detections:")
            for i, det in enumerate(result['detections'], 1):
                bbox = det['bbox']
                center = det['center']
                print(f"     {i}. {det['class_name']}: conf={det['confidence']:.3f}")
                print(f"        📍 BBox: [{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}]")
                print(f"        🎯 Center: [{center[0]}, {center[1]}]")
                print(f"        📏 Size: {det['width']}x{det['height']} (area: {det['area']})")
        else:
            print("   ❌ Không có detection nào")
        
        print(f"   🏷️ Unique classes: {result['unique_classes']}")
        print(f"   📈 Class counts: {result['class_counts']}")
    
    print(f"\n{'='*70}")
    print("📊 SO SÁNH KẾT QUẢ")
    print("="*70)
    
    for strategy, description in strategies:
        count = len(results[strategy]['detections'])
        classes = len(results[strategy]['unique_classes'])
        print(f"   {strategy:<25}: {count:>2} detections, {classes} classes")
    
    # Tìm strategy tốt nhất
    print(f"\n💡 KHUYẾN NGHỊ:")
    
    none_count = len(results['none']['detections'])
    best_class_location = len(results['best_per_class_and_location']['detections'])
    best_location = len(results['best_per_location']['detections'])
    best_class = len(results['best_per_class']['detections'])
    
    if none_count > 10:
        print(f"   ⚠️ Có {none_count} detections gốc - cần filter để tránh trùng lặp")
        if best_class_location > 0:
            print(f"   ✅ Nên dùng 'best_per_class_and_location' ({best_class_location} detections)")
        elif best_location > 0:
            print(f"   ⭕ Có thể dùng 'best_per_location' ({best_location} detections)")
        else:
            print(f"   🔄 Dùng 'best_per_class' ({best_class} detections)")
    elif none_count > 0:
        print(f"   ✅ Số detections hợp lý ({none_count}), có thể dùng filter nhẹ")
        print(f"   💡 Khuyến nghị: 'best_per_location' hoặc 'best_per_class_and_location'")
    else:
        print(f"   ❌ Không có detection nào - cần điều chỉnh threshold hoặc model")
    
    # Test với confidence threshold khác nhau
    print(f"\n{'='*70}")
    print("🔧 TEST VỚI CONFIDENCE THRESHOLD KHÁC NHAU")
    print("="*70)
    
    thresholds = [0.05, 0.1, 0.2, 0.3, 0.5]
    
    for threshold in thresholds:
        print(f"\n📊 Confidence threshold: {threshold}")
        
        detector_test = YOLODetector(
            model_path=r"C:\WorkSpace\OCRio\data\share\models\pt\ocr\OCR_QR_CCCD.pt",
            conf_threshold=threshold,
            iou_threshold=0.3
        )
        
        # Test với filter tốt nhất
        result = detector_test.detect(
            image_path,
            get_best_only=True,
            enhance=True,
            filter_strategy='best_per_class_and_location'
        )
        
        print(f"   Detections: {len(result['detections'])}")
        if result['detections']:
            avg_conf = sum(d['confidence'] for d in result['detections']) / len(result['detections'])
            max_conf = max(d['confidence'] for d in result['detections'])
            min_conf = min(d['confidence'] for d in result['detections'])
            print(f"   Confidence: avg={avg_conf:.3f}, max={max_conf:.3f}, min={min_conf:.3f}")


def test_location_filtering_detail():
    """Test chi tiết về location filtering"""
    
    print(f"\n{'='*70}")
    print("🎯 CHI TIẾT LOCATION FILTERING")
    print("="*70)
    
    detector = YOLODetector(
        model_path=r"C:\WorkSpace\OCRio\data\share\models\pt\ocr\OCR_QR_CCCD.pt",
        conf_threshold=0.05,  # Threshold thấp để có nhiều detections
        iou_threshold=0.2
    )
    
    image_path = r"C:\WorkSpace\OCRio\data\test\base_cccd_qr.jpg"
    
    # Get all detections
    all_result = detector.detect(
        image_path,
        get_best_only=False,
        enhance=True,
        filter_strategy='none'
    )
    
    print(f"📊 Tổng detections gốc: {len(all_result['detections'])}")
    
    if len(all_result['detections']) > 1:
        print("\n📍 Phân tích vị trí các detections:")
        
        for i, det in enumerate(all_result['detections']):
            center = det['center']
            bbox = det['bbox']
            print(f"   {i+1}. {det['class_name']}: conf={det['confidence']:.3f}")
            print(f"      Center: [{center[0]}, {center[1]}]")
            print(f"      BBox: [{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}]")
        
        # Test với khoảng cách khác nhau
        distances = [30, 50, 100, 150]
        
        print(f"\n🔍 Test với min_distance khác nhau:")
        
        for distance in distances:
            filtered = YOLODetector.get_best_results_per_location(
                all_result['detections'], 
                min_distance=distance
            )
            print(f"   min_distance={distance:>3}px: {len(filtered)} detections")
            
            if len(filtered) < len(all_result['detections']):
                removed = len(all_result['detections']) - len(filtered)
                print(f"                     (removed {removed} duplicates)")


if __name__ == "__main__":
    test_filter_strategies()
    test_location_filtering_detail()
