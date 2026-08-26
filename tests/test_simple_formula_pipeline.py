import unittest

import numpy as np

from src.pipeline.simple_formula_pipeline import SimpleFormulaPipeline


class Result:
    def __init__(self, payload):
        self.json = {"res": payload}


class LayoutFake:
    def predict(self, input, batch_size, layout_nms):
        self.batch_size = batch_size
        self.layout_nms = layout_nms
        return [
            Result(
                {
                    "boxes": [
                        {
                            "cls_id": 11,
                            "label": "formula",
                            "score": 0.95,
                            "coordinate": [10.2, 20.4, 90.1, 70.6],
                        },
                        {
                            "cls_id": 2,
                            "label": "text",
                            "score": 0.99,
                            "coordinate": [0, 0, 100, 20],
                        },
                    ]
                }
            )
        ]


class TextFake:
    def predict(self, input, batch_size):
        return [Result({"dt_polys": [[[1, 2], [10, 2], [10, 8], [1, 8]]], "dt_scores": [0.88]})]


class FormulaFake:
    def predict(self, crop, batch_size):
        assert crop.shape == (51, 80, 3)
        return [Result({"rec_formula": r"x^2+y^2=z^2"})]


class SimpleFormulaPipelineTest(unittest.TestCase):
    def test_predict_runs_only_layout_text_detection_and_formula(self):
        pipeline = SimpleFormulaPipeline(
            layout_model=LayoutFake(),
            text_detection_model=TextFake(),
            formula_model=FormulaFake(),
            min_layout_score=0.5,
            engine="onnxruntime",
            formula_engine="paddle_static",
        )

        output = pipeline.predict(np.zeros((100, 120, 3), dtype=np.uint8))

        self.assertEqual(output["engine"], "onnxruntime")
        self.assertEqual(output["formula_engine"], "paddle_static")
        self.assertEqual(len(output["layout"]["boxes"]), 2)
        self.assertEqual(output["text_detection"]["regions"][0]["score"], 0.88)
        self.assertEqual(output["formulas"]["regions"][0]["bbox"], [10, 20, 90, 71])
        self.assertEqual(output["formulas"]["regions"][0]["latex"], r"x^2+y^2=z^2")

    def test_no_formula_label_does_not_call_formula_model(self):
        class FormulaShouldNotRun:
            def predict(self, crop, batch_size):
                raise AssertionError("formula model must not run without formula layout boxes")

        class TextOnlyLayout:
            def predict(self, input, batch_size, layout_nms):
                return [Result({"boxes": [{"label": "text", "score": 0.9, "coordinate": [0, 0, 20, 20]}]})]

        pipeline = SimpleFormulaPipeline(
            layout_model=TextOnlyLayout(),
            text_detection_model=TextFake(),
            formula_model=FormulaShouldNotRun(),
        )
        output = pipeline.predict(np.zeros((20, 20, 3), dtype=np.uint8))
        self.assertEqual(output["formulas"]["regions"], [])


if __name__ == "__main__":
    unittest.main()
