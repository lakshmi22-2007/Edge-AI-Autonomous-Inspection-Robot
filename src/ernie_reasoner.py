"""Simple rule-checker wrapper that acts as the ERNIE reasoning integration point.

Replace internal logic with an on-device ERNIE runtime for real reasoning.
"""
from typing import Dict, Any, List


class ERNIEReasoner:
    def __init__(self, model_path: str = None):
        # TODO: load fine-tuned ERNIE small runtime
        self.model_path = model_path

    def analyze(self, ocr_results: List[Dict[str, Any]], rules: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze OCR results against rules and return a structured report.

        Returns structure:
          {"status": "ok"|"warning"|"critical", "messages": [...], "evidence": [...]} 
        """
        status = "ok"
        messages = []
        evidence = []

        # Example: check for gauge_pressure in OCR-extracted texts
        for det in ocr_results:
            text = det.get("text", "").upper()
            # naive numeric extraction
            try:
                if any(ch.isdigit() for ch in text):
                    # find first number token
                    import re

                    m = re.search(r"(\d+\.?\d*)", text)
                    if m:
                        val = float(m.group(1))
                        thresh = rules.get("gauge_pressure", {}).get("threshold")
                        if thresh is not None and val > float(thresh):
                            status = "critical"
                            messages.append(f"Gauge reading {val} exceeds {thresh}")
                            evidence.append(det)
            except Exception:
                continue

        # Simple keyword check for obscured signs
        keywords = rules.get("obscured_sign", {}).get("keywords", [])
        for det in ocr_results:
            txt = det.get("text", "")
            for kw in keywords:
                if kw.upper() in txt.upper():
                    messages.append(f"Found sign keyword: {kw}")
                    evidence.append(det)

        if status == "ok" and messages:
            status = "warning"

        return {"status": status, "messages": messages, "evidence": evidence}


if __name__ == "__main__":
    # quick sanity
    r = ERNIEReasoner()
    print(r.analyze([{"text": "120 PSI"}, {"text": "Do Not Operate"}], {"gauge_pressure": {"threshold": 80.0}, "obscured_sign": {"keywords": ["Do Not Operate"]}}))
