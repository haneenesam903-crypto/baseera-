import os, shutil, tempfile
import numpy as np
import cv2
import streamlit as st
from PIL import Image

IMG = (224, 224)

st.set_page_config(page_title="بصيرة | Baseera", page_icon="🔍")
st.markdown(
    "<style>.block-container{direction:rtl;text-align:right}</style>",
    unsafe_allow_html=True,
)


MODEL_REPO = "DeepfakeDetector2026/baseera-model"


def _prepare(path):
    import zipfile
    out = "/tmp/best.keras"
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            inner = [n for n in z.namelist() if n.lower().endswith(".keras")]
            if inner:
                with z.open(inner[0]) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                return out
    shutil.copy(path, out)
    return out


def find_model():
    import glob
    local = sorted(glob.glob("best*"))
    if local:
        return _prepare(local[0])
    from huggingface_hub import hf_hub_download, list_repo_files
    files = [f for f in list_repo_files(MODEL_REPO) if f.lower().startswith("best")]
    if not files:
        raise FileNotFoundError("no model file in " + MODEL_REPO)
    return _prepare(hf_hub_download(repo_id=MODEL_REPO, filename=files[0]))


@st.cache_resource(show_spinner="جاري تحميل النموذج...")
def load_model():
    import tensorflow as tf
    return tf.keras.models.load_model(find_model(), compile=False)


def p_real_image(img):
    x = np.array(img.convert("RGB").resize(IMG), dtype="float32")[None]
    return float(load_model().predict(x, verbose=0)[0][0])


def p_real_video(path, n=30):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    frames = []
    for i in np.linspace(0, total - 1, min(n, total)).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            f = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), IMG)
            frames.append(f.astype("float32"))
    cap.release()
    if not frames:
        return None, 0
    probs = load_model().predict(np.stack(frames), verbose=0).ravel()
    return float(probs.mean()), len(frames)


def show_result(p_real):
    label = "حقيقية" if p_real > 0.5 else "مزيفة"
    conf = p_real if p_real > 0.5 else 1 - p_real
    st.subheader("النتيجة: " + label)
    st.progress(min(max(conf, 0.0), 1.0))
    st.write("درجة الثقة: " + str(round(conf * 100, 1)) + "%")


st.title("🔍 بصيرة")
st.subheader("كاشف التزييف العميق")
st.warning(
    "النموذج متدرّب على وجوه مزيفة بنوع واحد (StyleGAN)، ودقته بتقل على أنواع "
    "تزييف تانية. النتيجة مؤشر مش حكم نهائي."
)

tab_img, tab_vid = st.tabs(["صورة", "فيديو"])

with tab_img:
    f = st.file_uploader("ارفع صورة وجه", type=["jpg", "jpeg", "png", "webp"])
    if f:
        img = Image.open(f)
        st.image(img, use_container_width=True)
        show_result(p_real_image(img))

with tab_vid:
    v = st.file_uploader("ارفع فيديو (الوش واضح وقريب)", type=["mp4", "mov", "avi"])
    if v:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(v.read())
            path = tmp.name
        avg, n = p_real_video(path)
        os.remove(path)
        if avg is None:
            st.error("تعذّر قراءة الفيديو")
        else:
            show_result(avg)
            st.caption("عدد الفريمات المحلّلة: " + str(n))
