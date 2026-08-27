"""Minimal document pipeline for layout, text detection and formula OCR.

The pipeline intentionally does not enable PP-StructureV3's optional modules
such as orientation, unwarping, tables, seals, charts or normal text OCR.

ONNX note: PaddleOCR currently documents ONNX Runtime support for layout and
text detection, while FormulaRecognition's documented engines do not include
ONNX Runtime.  Therefore formula OCR defaults to Paddle static inference and
can be switched independently when a future formula ONNX backend is available.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

try:
    import cv2
except ImportError:  # pragma: no cover - reported when a file path is used
    cv2 = None
import numpy as np

ImageInput = Union[str, os.PathLike[str], np.ndarray]


class PipelineDependencyError(RuntimeError):
    """Raised when PaddleOCR/PaddleX is not installed."""


class SimpleFormulaPipeline:
    """Run only layout, text detection and formula recognition.

    Parameters are deliberately independent so that layout and text detection
    can run with ONNX Runtime while formula recognition uses Paddle inference
    when the installed PaddleOCR version does not expose formula ONNX support.
    The model objects are injectable, which keeps unit tests free of large
    model downloads.
    """

    FORMULA_LABELS = {"formula", "equation", "math", "formula_number"}

    def __init__(
        self,
        *,
        layout_model_name: str = "PP-DocLayout-M",
        text_detection_model_name: str = "PP-OCRv6_small_det",
        formula_model_name: str = "PP-FormulaNet_plus-M",
        layout_model_dir: Optional[str] = None,
        text_detection_model_dir: Optional[str] = None,
        formula_model_dir: Optional[str] = None,
        engine: str = "onnxruntime",
        formula_engine: str = "paddle_static",
        device: str = "cpu",
        min_layout_score: float = 0.25,
        min_formula_score: float = 0.0,
        layout_model: Any = None,
        text_detection_model: Any = None,
        formula_model: Any = None,
        allow_engine_fallback: bool = True,
    ) -> None:
        self.layout_model_name = layout_model_name
        self.text_detection_model_name = text_detection_model_name
        self.formula_model_name = formula_model_name
        self.engine = engine
        self.formula_engine = formula_engine
        self.device = device
        self.min_layout_score = min_layout_score
        self.min_formula_score = min_formula_score
        self.layout_model_dir = layout_model_dir
        self.text_detection_model_dir = text_detection_model_dir
        self.formula_model_dir = formula_model_dir
        self.allow_engine_fallback = allow_engine_fallback
        self.resolved_engines = {
            "layout": engine,
            "text_detection": engine,
            "formula": formula_engine,
        }

        self.layout_model = layout_model
        self.text_detection_model = text_detection_model
        self.formula_model = formula_model

    @classmethod
    def from_environment(cls) -> "SimpleFormulaPipeline":
        """Build the pipeline from environment variables used by deployment."""
        return cls(
            layout_model_name=os.getenv("LAYOUT_MODEL_NAME", "PP-DocLayout-M"),
            text_detection_model_name=os.getenv(
                "TEXT_DETECTION_MODEL_NAME", "PP-OCRv6_small_det"
            ),
            formula_model_name=os.getenv(
                "FORMULA_MODEL_NAME", "PP-FormulaNet_plus-M"
            ),
            layout_model_dir=os.getenv("LAYOUT_MODEL_DIR") or None,
            text_detection_model_dir=os.getenv("TEXT_DETECTION_MODEL_DIR") or None,
            formula_model_dir=os.getenv("FORMULA_MODEL_DIR") or None,
            engine=os.getenv("OCR_ENGINE", "onnxruntime"),
            formula_engine=os.getenv("FORMULA_ENGINE", "paddle_static"),
            device=os.getenv("OCR_DEVICE", "cpu"),
            min_layout_score=float(os.getenv("LAYOUT_MIN_SCORE", "0.25")),
            min_formula_score=float(os.getenv("FORMULA_MIN_SCORE", "0.0")),
            allow_engine_fallback=os.getenv("OCR_ONNX_FALLBACK", "true").lower()
            not in {"0", "false", "no"},
        )

    def _create_model_with_fallback(self, factory: Any, kwargs: Dict[str, Any], role: str, requested_engine: str) -> Any:
        try:
            model = factory(**kwargs)
            self.resolved_engines[role] = requested_engine
            return model
        except ValueError as exc:
            message = str(exc).lower()
            missing_onnx = "does not provide a 'onnx' package" in message
            if not (
                requested_engine == "onnxruntime"
                and self.allow_engine_fallback
                and missing_onnx
            ):
                raise
            fallback_kwargs = dict(kwargs)
            fallback_kwargs["engine"] = "paddle_static"
            fallback_kwargs["engine_config"] = self._paddle_engine_config()
            model = factory(**fallback_kwargs)
            self.resolved_engines[role] = "paddle_static"
            return model

    def _paddle_engine_config(self) -> Dict[str, Any]:
        """Use the plain Paddle CPU path to avoid unsupported oneDNN PIR attrs."""
        if self.device.startswith("cpu"):
            return {
                "device_type": "cpu",
                "cpu_threads": int(os.getenv("OCR_CPU_THREADS", "4")),
                "run_mode": "paddle",
            }
        return {"device_type": self.device.split(":", 1)[0]}

    def _load_models(self) -> None:
        if self.layout_model is not None and self.text_detection_model is not None:
            if self.formula_model is not None:
                return
        try:
            from paddleocr import FormulaRecognition, LayoutDetection, TextDetection
        except ImportError as exc:
            raise PipelineDependencyError(
                "Install paddleocr and paddlepaddle before using the simple pipeline."
            ) from exc

        common = {"device": self.device}
        if self.layout_model is None:
            self.layout_model = self._create_model_with_fallback(
                LayoutDetection,
                {
                    "model_name": self.layout_model_name,
                    "model_dir": self.layout_model_dir,
                    "engine": self.engine,
                    **common,
                },
                "layout",
                self.engine,
            )
        if self.text_detection_model is None:
            self.text_detection_model = self._create_model_with_fallback(
                TextDetection,
                {
                    "model_name": self.text_detection_model_name,
                    "model_dir": self.text_detection_model_dir,
                    "engine": self.engine,
                    **common,
                },
                "text_detection",
                self.engine,
            )
        if self.formula_model is None:
            formula_kwargs = {
                "model_name": self.formula_model_name,
                "model_dir": self.formula_model_dir,
                "device": self.device,
                "engine": self.formula_engine,
                "engine_config": self._paddle_engine_config()
                if self.formula_engine == "paddle_static"
                else None,
            }
            self.formula_model = self._create_model_with_fallback(
                FormulaRecognition,
                formula_kwargs,
                "formula",
                self.formula_engine,
            )

    @staticmethod
    def _to_python(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, (np.bool_,)):
            return bool(value)
        if isinstance(value, dict):
            return {str(k): SimpleFormulaPipeline._to_python(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [SimpleFormulaPipeline._to_python(v) for v in value]
        return value

    @classmethod
    def _result_json(cls, result: Any) -> Dict[str, Any]:
        """Normalize PaddleOCR Result objects and test doubles to dictionaries."""
        data = getattr(result, "json", result)
        if callable(data):
            data = data()
        if isinstance(data, str):
            import json

            data = json.loads(data)
        if not isinstance(data, dict):
            raise ValueError(f"Unsupported PaddleOCR result type: {type(data)!r}")
        data = cls._to_python(data)
        # Some PaddleOCR versions expose {'res': {...}} while others expose the
        # result dictionary directly.
        inner = data.get("res")
        return inner if isinstance(inner, dict) else data

    @classmethod
    def _first_result(cls, prediction: Any) -> Dict[str, Any]:
        if isinstance(prediction, dict):
            return cls._result_json(prediction)
        if isinstance(prediction, Iterable):
            iterator = iter(prediction)
            try:
                return cls._result_json(next(iterator))
            except StopIteration as exc:
                raise ValueError("PaddleOCR returned no prediction result") from exc
        return cls._result_json(prediction)

    @staticmethod
    def _box_to_xyxy(coordinate: Sequence[float], width: int, height: int) -> List[int]:
        if len(coordinate) != 4:
            raise ValueError(f"Expected [x1, y1, x2, y2], got {coordinate!r}")
        x1, y1, x2, y2 = [float(v) for v in coordinate]
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        return [
            max(0, min(width, int(round(x1)))),
            max(0, min(height, int(round(y1)))),
            max(0, min(width, int(round(x2)))),
            max(0, min(height, int(round(y2)))),
        ]

    @classmethod
    def _layout_boxes(cls, layout: Dict[str, Any], width: int, height: int) -> List[Dict[str, Any]]:
        boxes = []
        for item in layout.get("boxes", []) or []:
            if not isinstance(item, dict) or "coordinate" not in item:
                continue
            score = float(item.get("score", 0.0))
            if score < 0.0:
                continue
            box = dict(item)
            box["score"] = score
            box["coordinate"] = cls._box_to_xyxy(item["coordinate"], width, height)
            boxes.append(box)
        return boxes

    @classmethod
    def _text_detection(cls, detection: Dict[str, Any]) -> List[Dict[str, Any]]:
        polygons = detection.get("dt_polys", []) or []
        scores = detection.get("dt_scores", []) or []
        result = []
        for index, polygon in enumerate(polygons):
            points = cls._to_python(polygon)
            score = float(scores[index]) if index < len(scores) else None
            result.append({"polygon": points, "score": score})
        return result

    def predict(self, input: ImageInput) -> Dict[str, Any]:
        """Return layout boxes, detected text polygons and LaTeX formulas."""
        self._load_models()
        image_path: Optional[str] = None
        if isinstance(input, (str, os.PathLike)):
            if cv2 is None:
                raise PipelineDependencyError(
                    "opencv-python is required when input is an image path."
                )
            image_path = str(input)
            image = cv2.imread(image_path)
        else:
            image = np.asarray(input)
        if image is None or image.size == 0:
            raise ValueError(f"Could not read input image: {input!r}")
        height, width = image.shape[:2]

        layout = self._first_result(
            self.layout_model.predict(input, batch_size=1, layout_nms=True)
        )
        detected = self._first_result(
            self.text_detection_model.predict(input, batch_size=1)
        )
        layout_boxes = self._layout_boxes(layout, width, height)
        formula_boxes = [
            box
            for box in layout_boxes
            if str(box.get("label", "")).lower() in self.FORMULA_LABELS
            and float(box.get("score", 0.0)) >= self.min_layout_score
        ]

        formulas: List[Dict[str, Any]] = []
        for index, box in enumerate(formula_boxes):
            x1, y1, x2, y2 = box["coordinate"]
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            formula_result = self._first_result(
                self.formula_model.predict(crop, batch_size=1)
            )
            latex = formula_result.get("rec_formula", "")
            confidence = formula_result.get(
                "rec_score", formula_result.get("score", None)
            )
            if confidence is not None:
                confidence = float(confidence)
                if confidence < self.min_formula_score:
                    continue
            formulas.append(
                {
                    "id": index,
                    "bbox": [x1, y1, x2, y2],
                    "layout_label": box.get("label", "formula"),
                    "layout_score": box.get("score"),
                    "latex": str(latex or ""),
                    "score": confidence,
                }
            )

        return {
            "input_path": image_path,
            "image_size": {"width": width, "height": height},
            "engine": self.engine,
            "formula_engine": self.formula_engine,
            "resolved_engines": dict(self.resolved_engines),
            "layout": {"model": self.layout_model_name, "boxes": layout_boxes},
            "text_detection": {
                "model": self.text_detection_model_name,
                "regions": self._text_detection(detected),
            },
            "formulas": {
                "model": self.formula_model_name,
                "regions": formulas,
            },
        }


_default_pipeline: Optional[SimpleFormulaPipeline] = None


def get_pipeline() -> SimpleFormulaPipeline:
    """Return a process-local lazy singleton for the HTTP service."""
    global _default_pipeline
    if _default_pipeline is None:
        _default_pipeline = SimpleFormulaPipeline.from_environment()
    return _default_pipeline
