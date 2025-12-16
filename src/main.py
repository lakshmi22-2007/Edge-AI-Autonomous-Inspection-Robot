"""Orchestrator: ties OCR, reasoner and robot controller together.

This is a simulation runner. Replace stubs with real device code for deployment.
"""
import yaml
import os
from pathlib import Path
from src.ocr_inference import PaddleOCRVL, load_image
from src.ernie_reasoner import ERNIEReasoner
from src.robot_controller import RDKX5Controller


def load_config(path: str = "../config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_pipeline(config_path: str = None):
    root = Path(__file__).resolve().parents[1]
    config_path = config_path or root / "config.yaml"
    cfg = load_config(str(config_path))

    ocr = PaddleOCRVL()
    reasoner = ERNIEReasoner()
    robot = RDKX5Controller()
    robot.connect()

    waypoints = cfg.get("waypoints", [])
    rules = cfg.get("safety_rules", {})

    for wp in waypoints:
        name = wp.get("name")
        img_path = wp.get("image")
        print(f"Inspecting {name} -> {img_path}")

        # In real robot: robot.move_to(name) and capture_image()
        if img_path and os.path.exists(Path(root) / img_path):
            image = load_image(str(Path(root) / img_path))
        else:
            robot.move_to(name)
            image = robot.capture_image()

        ocr_results = ocr.run_inference(image)
        report = reasoner.analyze(ocr_results, rules)

        print(f"Report for {name}:", report)

        if report.get("status") == "critical":
            payload = {
                "point": name,
                "report": report,
            }
            robot.send_alert(payload)


if __name__ == "__main__":
    run_pipeline()
