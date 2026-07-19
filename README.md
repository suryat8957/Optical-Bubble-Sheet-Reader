# Optical Bubble Sheet Reader

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20UI-red)

A polished OMR checker built with Python, OpenCV, NumPy, and Streamlit. The app reads a multiple-choice answer sheet, detects the document, warps it into a top-down view, identifies filled bubbles, grades the response sheet against a predefined answer key, and shows the result in a clean browser-based UI.

Suggested GitHub description: Browser-based OMR grader built with OpenCV and Streamlit.

## Why This Project
This project is a strong computer vision portfolio piece because it demonstrates the full pipeline from image preprocessing to document extraction, bubble analysis, scoring, and presentation. It avoids OCR and deep learning, which makes the logic transparent and easier to study.

## Key Features
- Detects the answer sheet from a photographed or scanned image.
- Applies perspective correction for a clean top-down view.
- Detects and sorts answer bubbles automatically.
- Grades answers against a fixed answer key.
- Highlights correct and incorrect responses on the output image.
- Shows score, accuracy, bubble count, and answer breakdown in Streamlit.
- Includes a sample image for quick testing.
- Saves the graded result to the `output/` folder.

## Demo Flow
1. Upload an OMR sheet in the Streamlit app.
2. The app preprocesses the image and detects the page.
3. Bubbles are extracted and graded question by question.
4. The final score and a marked-up result image are shown instantly.

## Tech Stack
- Python 3.x
- OpenCV (`cv2`)
- NumPy
- Streamlit

## Project Structure
```text
.
├── docs/
│   └── presentation/
│       └── Automated_OMR_Scanner.pptx
├── images/
│   └── sample_sheet.jpg
├── output/
│   └── .gitkeep
├── omr_reader.py
├── streamlit_app.py
├── README.md
├── requirements.txt
└── .gitignore
```

## Getting Started

### 1) Clone the repository
```bash
git clone <your-repo-url>
cd OMR-Reader
```

### 2) Create and activate a virtual environment
```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3) Install dependencies
```bash
pip install -r requirements.txt
```

## How To Run

### Streamlit UI
```bash
streamlit run streamlit_app.py
```

### Command-line version
```bash
python omr_reader.py
```

## Using Your Own Sheet
1. Put the sheet image in the `images/` folder.
2. Rename it to `sample_sheet.jpg` or update the path inside `omr_reader.py`.
3. Make sure the image is clear, well lit, and shows the full page.

## Output
The processed image is saved to `output/result.jpg` when the CLI script runs, and the Streamlit app also provides a download button for the graded result.

## Screenshots

### Streamlit dashboard
![Streamlit dashboard](docs/screenshots/streamlit-dashboard.png)

### Graded result
![Graded result](docs/screenshots/graded-result.jpg)

### Sample input sheet
![Sample input sheet](images/sample_sheet.jpg)

## Presentation File
The project presentation is stored in `docs/presentation/Automated_OMR_Scanner.pptx` so the repository keeps source code and project material neatly separated.

## Troubleshooting
- If the app cannot find the paper, use a clearer image with the full sheet visible.
- If bubble detection is inaccurate, reduce image tilt, improve lighting, and avoid heavy shadows.
- If Streamlit does not launch, ensure dependencies are installed in the active virtual environment.
- If you changed the sheet layout, update the answer key and bubble assumptions in `omr_reader.py`.

## Future Improvements
- Webcam support for live grading.
- Support for more sheet layouts and question counts.
- Automatic answer-key creation from a master sheet.
- PDF import support for scanned documents.

## Notes
- Generated output files are ignored by git.
- Python caches and local virtual environments are excluded through `.gitignore`.
