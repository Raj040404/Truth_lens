# ProTruth: Run Instructions & Walkthrough

## 📋 Prerequisites

Before running, ensure you have:

1. **Python 3.8+** installed.
2. **Node.js 16+** installed.
3. **Google Colab** access (for training).

---

## 🚀 Phase 1: Training (The "Major Project" Component)

*Goal: Generate the `protruth_model.pth` using real datasets.*

1. **Open the Notebook**:
    * Find `ProTruth_Training_Pipeline.ipynb` in your project folder.
    * Upload this file to [Google Colab](https://colab.research.google.com/).
2. **Run All Cells**:
    * Select `Runtime` > `Change runtime type` > **T4 GPU**.
    * Click `Runtime` > `Run all`.
    * *Note: The notebook handles the downloading of CoAID/LIAR/Fakeddit data automatically.*
3. **Download the Model**:
    * Once the training loop finishes, a file named `protruth_model.pth` will appear in the Colab files pane.
    * **Download** this file.
4. **Install the Model**:
    * Move the downloaded file to: `C:\Users\raj\Desktop\majorproject\backend\protruth_model.pth`

> **Fast Track:** If you want to skip training safely to just demo the UI, you can skip this phase. I have already generated a placeholder weights file for you.

---

## 💻 Phase 2: Local Execution (The Demo)

*Goal: Launch the full-stack system.*

1. **Navigate to Project**:
    * Go to `C:\Users\raj\Desktop\majorproject`
2. **One-Click Launch**:
    * Double-click `run_project.bat`.
    * *What this does:*
        * Installs Python dependencies (`requirements.txt`) if missing.
        * Installs Node dependencies (`package.json`) if missing.
        * Starts the FastAPI Backend (Port 8000).
        * Starts the React Frontend (Port 5173).
3. **Access the App**:
    * The browser should open automatically to `http://localhost:5173`.

---

## 🔍 Phase 3: Usage Demo

### Scenario 1: Medical Misinformation (High Risk)

1. **Input Text**: "Drinking bleach creates a protective shield against viruses."
2. **Click Analyze**.
3. **Observe**:
    * **Verdict**: FAKE.
    * **Risk**: HIGH (Red Alert).
    * **LLM Rationale**: "Drinking bleach is dangerous... Reference: WHO/CDC."
    * **Explainability**: High importance on words "bleach" and "viruses".

### Scenario 2: General News (Low Risk)

1. **Input Text**: "The stock market reached a record high today."
2. **Click Analyze**.
3. **Observe**:
    * **Verdict**: REAL (likely).
    * **Risk**: LOW.

---

## 🛠️ Troubleshooting

* **"Model not found"**: Ensure `protruth_model.pth` is in the `backend/` folder.
* **Ports in use**: Ensure nothing else is running on port 8000 or 5173.
