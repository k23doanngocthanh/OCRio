# OCRio – Minimal Formula Document Pipeline

OCRio hiện có pipeline tối giản gồm đúng ba bước: **layout detection**, **text detection** và **formula recognition**. Các module tùy chọn của PP-StructureV3 như document orientation, unwarping, textline orientation, table, seal, chart và OCR nhận dạng văn bản thông thường không được khởi tạo.

## Kiến trúc

| Bước | Model mặc định | Engine mặc định | Kết quả |
| --- | --- | --- | --- |
| Layout | `PP-DocLayout-M` | `onnxruntime` | Các vùng `text`, `table`, `image`, `formula`, … |
| Text detection | `PP-OCRv6_small_det` | `onnxruntime` | Polygon và confidence của vùng chữ |
| Formula OCR | `PP-FormulaNet_plus-M` | `paddle_static` | LaTeX trong trường `latex` |

PaddleOCR hiện cung cấp ví dụ ONNX Runtime cho layout detection và text detection. Tài liệu FormulaRecognition hiện liệt kê các engine Paddle/Transformers nhưng không liệt kê `onnxruntime`; vì vậy pipeline dùng **ONNX cho hai model detection** và **Paddle static làm fallback bắt buộc cho formula**. Khi PaddleOCR công bố formula ONNX chính thức, chỉ cần đặt `FORMULA_ENGINE=onnxruntime` và kiểm tra model tương ứng. Xem [PaddleOCR PP-StructureV3](https://www.paddleocr.ai/main/en/version3.x/pipeline_usage/PP-StructureV3.html#42-model-deployment), [Layout Detection](https://paddlepaddle.github.io/PaddleOCR/main/en/version3.x/module_usage/layout_detection.html), [Text Detection](https://paddlepaddle.github.io/PaddleOCR/main/en/version3.x/module_usage/text_detection.html) và [Formula Recognition](https://paddlepaddle.github.io/PaddleOCR/main/en/version3.x/module_usage/formula_recognition.html).

## Cài đặt

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requitements.txt
```

Trên máy NVIDIA, cài `onnxruntime-gpu` thay cho `onnxruntime`, sau đó đặt `OCR_DEVICE=gpu:0`. Formula recognition vẫn cần PaddlePaddle nếu `FORMULA_ENGINE=paddle_static`.

## Chạy API

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

Kiểm tra cấu hình mà không tải model:

```bash
curl http://localhost:8000/api/formula/health
```

Gửi một ảnh tài liệu:

```bash
curl -X POST http://localhost:8000/api/formula/ \
  -F "file=@/path/to/document.png"
```

Response có dạng:

```json
{
  "filename": "document.png",
  "image_size": {"width": 1600, "height": 2200},
  "engine": "onnxruntime",
  "formula_engine": "paddle_static",
  "layout": {
    "model": "PP-DocLayout-M",
    "boxes": []
  },
  "text_detection": {
    "model": "PP-OCRv6_small_det",
    "regions": []
  },
  "formulas": {
    "model": "PP-FormulaNet_plus-M",
    "regions": [
      {
        "id": 0,
        "bbox": [100, 300, 900, 460],
        "layout_label": "formula",
        "layout_score": 0.91,
        "latex": "x^2 + y^2 = z^2",
        "score": null
      }
    ]
  }
}
```

## Cấu hình bằng biến môi trường

| Biến | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `OCR_ENGINE` | `onnxruntime` | Engine cho layout và text detection |
| `FORMULA_ENGINE` | `paddle_static` | Engine riêng của formula OCR |
| `OCR_DEVICE` | `cpu` | `cpu`, `gpu`, hoặc `gpu:0` |
| `LAYOUT_MODEL_NAME` | `PP-DocLayout-M` | Tên layout model |
| `TEXT_DETECTION_MODEL_NAME` | `PP-OCRv6_small_det` | Tên text detection model |
| `FORMULA_MODEL_NAME` | `PP-FormulaNet_plus-M` | Tên formula model |
| `LAYOUT_MODEL_DIR` | rỗng | Thư mục model local, nếu có |
| `TEXT_DETECTION_MODEL_DIR` | rỗng | Thư mục model local, nếu có |
| `FORMULA_MODEL_DIR` | rỗng | Thư mục model local, nếu có |
| `LAYOUT_MIN_SCORE` | `0.25` | Ngưỡng chọn vùng layout để tìm công thức |
| `FORMULA_MIN_SCORE` | `0.0` | Ngưỡng confidence formula nếu model trả score |
| `OCR_ONNX_FALLBACK` | `true` | Tự động dùng Paddle static nếu model không có package ONNX |
| `OCR_CPU_THREADS` | `4` | Số thread khi fallback sang Paddle CPU |

Ví dụ:

```bash
export OCR_ENGINE=onnxruntime
export FORMULA_ENGINE=paddle_static
export OCR_DEVICE=cpu
export PADDLE_PDX_MODEL_SOURCE=BOS
uvicorn main:app --host 0.0.0.0 --port 8000
```

## Chuyển model sang ONNX

PaddleOCR hướng dẫn cài plugin Paddle2ONNX của PaddleX rồi chạy lệnh `paddlex --paddle2onnx`. Cài plugin trước:

```bash
paddlex --install paddle2onnx
```

Script tiện ích trong repository giữ nguyên cơ chế đó:

```bash
./scripts/export_to_onnx.sh \
  /models/PP-DocLayout-M_infer \
  data/share/models/onnx/layout

./scripts/export_to_onnx.sh \
  /models/PP-OCRv6_small_det_infer \
  data/share/models/onnx/text_detection
```

Sau khi export, đặt `LAYOUT_MODEL_DIR` và `TEXT_DETECTION_MODEL_DIR` trỏ tới thư mục model ONNX. Không commit model binary lớn vào Git; nên lưu chúng trong volume/model registry khi deploy.

```bash
export LAYOUT_MODEL_DIR=/models/PP-DocLayout-M_onnx
export TEXT_DETECTION_MODEL_DIR=/models/PP-OCRv6_small_det_onnx
export FORMULA_MODEL_DIR=/models/PP-FormulaNet_plus-M_infer
```

Chạy trực tiếp trên một ảnh thay vì qua HTTP:

```bash
PYTHONPATH=. python scripts/run_simple_pipeline.py /path/to/document.png --output result.json
```

Lưu ý quan trọng: tài liệu PP-StructureV3 có ví dụ `engine=onnxruntime` nhưng đồng thời ghi rõ formula recognition cần tắt trong cấu hình ONNX hiện tại. Ngoài ra, không phải model layout nào cũng có package ONNX chính thức; pipeline phát hiện lỗi `does not provide a 'onnx' package` và tự fallback module đó sang Paddle static khi `OCR_ONNX_FALLBACK=true`. Trường `resolved_engines` trong JSON cho biết engine thực tế của từng module. Vì vậy cấu hình trên là **hybrid ONNX/Paddle**, không giả vờ rằng formula hoặc layout luôn chạy được bằng ONNX khi model/backend tương ứng chưa tồn tại.

## Ghi chú triển khai

Pipeline khởi tạo model theo kiểu lazy singleton: endpoint health không tải trọng số, còn lần gọi inference đầu tiên mới khởi tạo model. Layout model phải có nhãn `formula` để formula crop được đưa sang PP-FormulaNet. Text detection chỉ trả về polygon và confidence, không thực hiện text recognition; đây là chủ ý để đúng phạm vi ba module đã yêu cầu.

## License và tài liệu tham chiếu

Repository gốc sử dụng license theo file `LICENSE`. Các model và runtime PaddleOCR/PaddleX tuân theo license và điều khoản tương ứng của dự án upstream.

[1]: https://www.paddleocr.ai/main/en/version3.x/pipeline_usage/PP-StructureV3.html#42-model-deployment "PP-StructureV3 Model Deployment"
[2]: https://paddlepaddle.github.io/PaddleOCR/main/en/version3.x/module_usage/layout_detection.html "PaddleOCR Layout Detection Module"
[3]: https://paddlepaddle.github.io/PaddleOCR/main/en/version3.x/module_usage/text_detection.html "PaddleOCR Text Detection Module"
[4]: https://paddlepaddle.github.io/PaddleOCR/main/en/version3.x/module_usage/formula_recognition.html "PaddleOCR Formula Recognition Module"
[5]: https://paddlepaddle.github.io/PaddleOCR/latest/en/version3.x/inference_deployment/others/obtaining_onnx_models.html "PaddleOCR Obtaining ONNX Models"
