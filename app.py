import io
import numpy as np
import torch
import streamlit as st
from PIL import Image, ImageOps
from fastai.vision.all import load_learner
from huggingface_hub import hf_hub_download

REPO_ID = "pitagoras1729/clasificador-nubes"
FILENAME = "clasificador_tipos_nubes.pkl"

st.set_page_config(page_title="Clasificador de tipos de nubes", layout="centered")
st.title("Clasificador de tipos de nubes")
st.write(
    "Sube una fotografía del cielo para estimar a cuál de las 11 clases de nubes "
    "se parece más. En el cielo real pueden mezclarse varias capas al mismo tiempo, "
    "por lo que el resultado es orientativo."
)

@st.cache_resource
def cargar_modelo():
    ruta = hf_hub_download(repo_id=REPO_ID, filename=FILENAME)
    learn = load_learner(ruta, cpu=True)
    learn.model.cpu().eval()
    return learn

def obtener_params_preprocesado(learn):
    size = (224, 224)
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

    for pipe_name in ("after_item", "after_batch"):
        try:
            for t in getattr(learn.dls, pipe_name, []):
                s = getattr(t, "size", None)
                if isinstance(s, int) and not isinstance(s, bool) and s >= 32:
                    size = (s, s)
                elif (
                    isinstance(s, (tuple, list))
                    and len(s) == 2
                    and all(isinstance(v, int) and not isinstance(v, bool) and v >= 32 for v in s)
                ):
                    size = (int(s[0]), int(s[1]))
        except Exception:
            pass

    try:
        for t in getattr(learn.dls, "after_batch", []):
            m = getattr(t, "mean", None)
            sd = getattr(t, "std", None)
            if m is not None and sd is not None:
                mt = torch.as_tensor(m, dtype=torch.float32).detach().cpu().reshape(-1)
                st_ = torch.as_tensor(sd, dtype=torch.float32).detach().cpu().reshape(-1)
                if mt.numel() == 3 and st_.numel() == 3:
                    mean = mt.view(3, 1, 1)
                    std = st_.view(3, 1, 1)
                    break
    except Exception:
        pass

    return size, mean, std

learn = cargar_modelo()
labels = [str(c) for c in learn.dls.vocab]
IMG_SIZE, NORM_MEAN, NORM_STD = obtener_params_preprocesado(learn)

archivo = st.file_uploader(
    "Sube una foto del cielo",
    type=["jpg", "jpeg", "png", "webp", "bmp"],
)

if archivo is not None:
    try:
        raw = archivo.getvalue()
        st.image(raw, caption="Imagen subida")

        img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
        # PIL usa (ancho, alto) y fastai almacena (alto, ancho)
        img = ImageOps.fit(img, (IMG_SIZE[1], IMG_SIZE[0]), method=Image.Resampling.BILINEAR)

        arr = np.asarray(img, dtype=np.float32) / 255.0
        x = torch.from_numpy(arr).permute(2, 0, 1)
        x = ((x - NORM_MEAN) / NORM_STD).unsqueeze(0)

        with torch.no_grad():
            logits = learn.model(x)
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
            probs = torch.softmax(logits[0], dim=0).cpu().numpy()

        resultados = sorted(
            [(labels[i], float(probs[i])) for i in range(len(labels))],
            key=lambda item: item[1],
            reverse=True,
        )[:3]

        st.subheader("Top 3 predicciones")
        for etiqueta, prob in resultados:
            st.write(f"**{etiqueta}**: {prob * 100:.1f}%")
            st.progress(min(max(prob, 0.0), 1.0))
    except Exception as e:
        st.error(f"Error al procesar la imagen ({type(e).__name__}): {e}")
