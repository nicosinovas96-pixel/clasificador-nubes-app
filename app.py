import io
import streamlit as st
from fastai.vision.all import load_learner, PILImage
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
    return load_learner(ruta)

learn = cargar_modelo()
labels = [str(c) for c in learn.dls.vocab]

archivo = st.file_uploader(
    "Sube una foto del cielo",
    type=["jpg", "jpeg", "png", "webp", "bmp"],
)

if archivo is not None:
    raw = archivo.getvalue()
    st.image(raw, caption="Imagen subida")
    img = PILImage.create(io.BytesIO(raw))
    pred, pred_idx, probs = learn.predict(img)
    resultados = sorted(
        [(labels[i], float(probs[i])) for i in range(len(labels))],
        key=lambda x: x[1],
        reverse=True,
    )[:3]
    st.subheader("Top 3 predicciones")
    for etiqueta, prob in resultados:
        st.write(f"**{etiqueta}**: {prob * 100:.1f}%")
        st.progress(min(max(prob, 0.0), 1.0))
