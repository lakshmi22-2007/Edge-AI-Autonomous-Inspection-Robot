"""OCR inference stub and integration point for PaddleOCR-VL (Paddle Lite).

Replace `PaddleOCRVL` methods with real Paddle Lite calls when deploying to RDK X5.
"""
from typing import List, Dict, Any
from PIL import Image


class PaddleOCRVL:
    def __init__(self, model_path: str = None, device: str = "cpu", use_paddle_lite: bool = False):
        """High-level OCR wrapper.

        - If `use_paddle_lite` is True this will attempt to use the `paddlelite` Python binding
          (available on-device) to run an optimized PaddleOCR-VL model.
        - Otherwise this acts as a simple stub / placeholder for local testing.
        """
        self.model_path = model_path
        self.device = device
        self.use_paddle_lite = use_paddle_lite

        self._lite = None
        if use_paddle_lite:
            try:
                import paddlelite as pl  # type: ignore

                self._lite = pl
                # Real init would create a predictor from model file / dir
            except Exception:
                self._lite = None

    def run_inference(self, image: Image.Image) -> List[Dict[str, Any]]:
        """Run OCR on an image and return list of detections.

        Each detection is a dict like:
          {"text": str, "confidence": float, "bbox": [x1,y1,x2,y2]}
        """
        if self.use_paddle_lite and self._lite is not None:
            return self._run_paddle_lite(image)

        # Placeholder local implementation for simulation
        return [
            {
                "text": "SAMPLE_LABEL",
                "confidence": 0.98,
                "bbox": [10, 10, 200, 60],
            }
        ]

    def _run_paddle_lite(self, image: Image.Image) -> List[Dict[str, Any]]:
        """Example implementation sketch for Paddle Lite inference.

        Note: This requires the `paddlelite` Python binding on the target device. The exact
        initialization depends on the model export (combined model dir vs program/params).
        """
        pl = self._lite
        # The following shows a conceptual flow; adapt to the device SDK and binding.
        try:
            # Example (pseudo-code): create config, load model, create predictor
            # config = pl.Config()
            # config.set_model_file(self.model_path + '/model.nb')
            # config.set_threads(2)
            # predictor = pl.create_predictor(config)

            # Preprocess the image into the input tensor expected by the model
            # Run predictor.run(), then postprocess to extract text + bbox + confidence

            # For now, return a placeholder to keep the pipeline working.
            return [
                {"text": "RL_PADDLE_LABEL", "confidence": 0.95, "bbox": [12, 12, 210, 65]}
            ]
        except Exception:
            # Fall back to placeholder on error
            return [
                {"text": "SAMPLE_LABEL", "confidence": 0.5, "bbox": [0, 0, 1, 1]}
            ]


def load_image(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


if __name__ == "__main__":
    # quick local test
    img = load_image("../data/point_1.jpg")
    ocr = PaddleOCRVL()
    print(ocr.run_inference(img))
