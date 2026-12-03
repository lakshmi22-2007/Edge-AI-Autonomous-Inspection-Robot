# 🏆 Edge-AI Autonomous Inspection Robot (RDK X5)
### Winner – ERNIE AI Developer Challenge

**Guardian-Bot** is an Edge-AI-powered autonomous inspection robot designed to improve industrial safety through real-time hazard detection, intelligent inspection, and automated safety reporting.

Developed as part of the **ERNIE AI Developer Challenge**, Guardian-Bot combines **PaddleOCR-VL** with a fine-tuned **ERNIE 4.5** model to analyze industrial environments, identify potential safety violations, and generate actionable alerts using edge-based AI processing.

🔗 **GitHub Repository:** [Edge-AI Autonomous Inspection Robot](https://github.com/lakshmi22-2007/Edge-AI-Autonomous-Inspection-Robot)

---

## 🏆 Achievement

**Winner – ERNIE AI Developer Challenge**

Recognized for developing Guardian-Bot, an intelligent edge-AI solution that combines autonomous robotics, visual understanding, and AI-powered reasoning for industrial safety monitoring.

---

## Project Overview

Industrial environments require continuous monitoring to identify unsafe conditions, safety violations, and potential hazards. Traditional inspection methods often rely on manual monitoring, making the process time-consuming and inefficient.

**Guardian-Bot** addresses this challenge through an autonomous inspection system powered by Edge AI.

The robot captures images at designated inspection points, extracts relevant information using PaddleOCR-VL, and analyzes the extracted information using a fine-tuned ERNIE 4.5 model.

Based on the analysis, the system identifies potential safety violations, triggers alerts, and generates inspection reports.

### Key Objectives
- Automate industrial safety inspections.
- Detect potential hazards and safety violations.
- Extract and understand visual information using PaddleOCR-VL.
- Apply intelligent reasoning using fine-tuned ERNIE 4.5.
- Enable low-latency, edge-based AI processing.

---

##  Key Features

- **Autonomous Inspection:** Automated inspection across predefined industrial waypoints.
- **AI-Powered Vision:** Uses PaddleOCR-VL for extracting and understanding text from captured industrial images.
- **Intelligent Reasoning:** Integrates fine-tuned ERNIE 4.5 for contextual analysis and safety rule evaluation.
- **Hazard Detection:** Identifies potential safety violations and triggers alerts.
- **Automated Reporting:** Generates structured inspection reports based on detected conditions.
- **Edge-AI Architecture:** Designed for deployment on the D-Robotics RDK X5 platform.
- **Modular Pipeline:** Separates vision, reasoning, robot control, and orchestration.

---

## Technology Stack

| Component | Technology |
|---|---|
| Edge AI Platform | D-Robotics RDK X5 |
| Vision & OCR | PaddleOCR-VL |
| AI Reasoning | Fine-tuned ERNIE 4.5 |
| Programming Language | Python |
| Model Optimization | Paddle Lite |
| Configuration | YAML |
| Robot Integration | RDK X5 SDK |

---

## System Architecture

The system follows a modular, edge-first processing pipeline:

1. **Image Acquisition:** Captures images at predefined industrial inspection points.
2. **Visual Understanding:** PaddleOCR-VL processes images and extracts relevant information.
3. **AI Reasoning:** Fine-tuned ERNIE 4.5 analyzes the extracted information against predefined safety rules.
4. **Hazard Evaluation:** Identifies potential safety violations and determines whether an alert is required.
5. **Alert & Reporting:** Generates safety alerts and structured inspection reports.
6. **Robot Orchestration:** Coordinates inspection workflows through the RDK X5 robot-control interface.

---

## Project Structure

```text
Edge-AI-Autonomous-Inspection-Robot/
│
├── src/
│   ├── ocr_inference.py       # PaddleOCR-VL integration
│   ├── ernie_reasoner.py      # ERNIE 4.5 reasoning module
│   ├── robot_controller.py    # RDK X5 robot control
│   └── main.py                # Pipeline orchestration
│
├── data/                      # Inspection sample images
├── config.yaml                # Waypoints and safety rules
├── requirements.txt           # Python dependencies
├── edge_ai_rdkx5/
│   └── DEPLOYMENT_NOTES.md    # Edge deployment documentation
│
└── README.md
```

---

##  Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/lakshmi22-2007/Edge-AI-Autonomous-Inspection-Robot.git

cd Edge-AI-Autonomous-Inspection-Robot
```

### 2. Create a Virtual Environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Inspection Points

Update `config.yaml` with the required inspection waypoints and industrial safety rules.

### 5. Run the Local Simulation

Place sample inspection images inside the `data/` directory using names such as `point_1.jpg`.

Execute the pipeline:

```bash
python -m src.main
```

---

##  Edge Deployment – D-Robotics RDK X5

The project follows an edge-first architecture targeting the D-Robotics RDK X5 platform.

Key deployment considerations include:

- Integrating PaddleOCR-VL with the Paddle Lite runtime.
- Optimizing the OCR model through quantization and compilation.
- Deploying the fine-tuned ERNIE 4.5 reasoning model using an optimized local inference runtime.
- Integrating the official RDK X5 SDK for image acquisition, robot movement, and telemetry.
- Optimizing inference latency and resource utilization for edge execution.

For additional deployment information, refer to:

`edge_ai_rdkx5/DEPLOYMENT_NOTES.md`

---

## Impact

Guardian-Bot demonstrates how multimodal AI, edge computing, and autonomous robotics can be combined to build intelligent industrial safety systems.

By bringing visual understanding, contextual reasoning, and autonomous inspection together, the project explores a scalable approach to reducing manual inspection effort and improving industrial safety monitoring.

---

## 👨‍💻 Achievement & Recognition

🏆 **Winner – ERNIE AI Developer Challenge**

**Project:** Guardian-Bot  
**Domain:** Edge AI | Autonomous Robotics | Industrial Safety  
**AI Models:** PaddleOCR-VL | Fine-tuned ERNIE 4.5  
**Hardware Platform:** D-Robotics RDK X5

---

 If you find this project interesting, consider giving the repository a star!
