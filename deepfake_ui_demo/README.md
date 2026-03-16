# DeepCheck — Demo UI for Deepfake Detection

This is a minimal but serviceable UI that wraps a deepfake detector into a web app.

## Two ways to demo

### 1) Django web app (with upload form + API)

```bash
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd deepcheck
python manage.py migrate
python manage.py runserver
```

Open http://localhost:8000 and upload an audio/video file.
You also have a simple API:

```bash
curl -F "file=@/path/to/clip.mp3" http://localhost:8000/api/predict/
```

> **Model file**: If you have a trained model from the notebook (e.g., a scikit-learn pipeline),
save it to `deepcheck/detector/model.pkl`. If not present, the app uses a synthetic logistic
regression as a placeholder so the UI remains demonstrable.

### 2) Gradio one-file demo

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd deepcheck
python gradio_app.py
```

## Integrating your notebook model

If your Colab/Jupyter notebook exports a trained model, save it with:

```python
import joblib
joblib.dump(pipeline, "model.pkl")  # where `pipeline.predict_proba(X)` works
```

Then place `model.pkl` at `deepcheck/detector/model.pkl` before running the app.

## Notes

- Video files are supported via moviepy; the app extracts audio then runs analysis.
- For a class demo, keep clips short (≤ 60s) for snappy latency.
- This is not production hardened: no async queue, no auth, and simple error handling.
- You can add Celery/Redis later for background processing and progress bars.
