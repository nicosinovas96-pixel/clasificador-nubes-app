# Cloud Type Classifier

Web app that classifies sky photographs into the **11 classic cloud types** (JPG, JPEG, PNG, WEBP, or BMP), returning the **Top 3** predictions with indicative confidence percentages and visual progress bars.

Trained in Google Colab with **`fastai`**; the `clasificador_tipos_nubes.pkl` model (115 MB) is hosted on [Hugging Face (`pitagoras1729/clasificador-nubes`)](https://huggingface.co/pitagoras1729/clasificador-nubes) and cached via `huggingface_hub` and `@st.cache_resource`.

Inference runs directly on `learn.model` in **PyTorch** (CPU, `torch.no_grad()`) with EXIF orientation correction, RGB conversion, bilinear resize/crop, normalization parameters read from the `.pkl`, and `softmax`—bypassing the `TypeError` triggered by `learn.predict()` on Python 3.14.

**Files:** `app.py` (UI and inference pipeline) and `requirements.txt` (`streamlit`, `fastai`, `timm`, `huggingface_hub`, `pillow`).

**Live demo:** [https://clasificador-nubes-app-oavdj5mipwwtwuj45bln3v.streamlit.app/] *(if the app sleeps after inactivity on the free tier, just click the wake-up button).*
