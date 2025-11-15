
# palm-astro (PLAM-2 ready)

This version of **Palm-Astro** is pre-configured to work with the **PLAM-2** dataset on Roboflow (https://universe.roboflow.com/plam/plam-2/dataset/1).

## Quick start (VSCode)

1. Open this folder in VSCode.
2. Create a Python virtual environment and activate it:
   ```bash
   python3 -m venv venv
   source venv/bin/activate   # macOS / Linux
   .\venv\Scripts\activate  # Windows (PowerShell)
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Download PLAM-2 dataset from Roboflow using the included notebook:
   - Open `train_segmentation.ipynb` and replace `YOUR_API_KEY_HERE` with your Roboflow API key.
   - Run the first cell to download the dataset into `data/`.
5. Prepare your training folders (the notebook will guide the expected structure), train a model, and place the saved weights at `results/segmentation_model.pth`.
6. Run the demo:
   ```bash
   streamlit run app.py
   ```

## Notes on Dataset & Licensing
- Please review PLAM-2's license on Roboflow before using. This repository **does not** redistribute the dataset—download it via Roboflow using your account.
- The included sample image is synthetic and only for demo/testing the pipeline.

## Files
- `train_segmentation.ipynb` — Notebook to download PLAM-2 and start training.
- `app.py` — Streamlit demo.
- `utils/feature_extraction.py` — Feature extraction code.
- `utils/classifier.py` — Classifier helpers.
- `results/` — Place model weights here: `segmentation_model.pth`, `palm_classifier.pkl`.
- `requirements.txt` — Dependencies.
