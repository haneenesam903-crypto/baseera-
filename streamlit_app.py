import os, shutil
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

IMG = (224, 224)
MODEL_REPO = "DeepfakeDetector2026/baseera-model"

st.set_page_config(page_title="بصيرة | Baseera", page_icon="🔍", layout="centered")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;700;900&display=swap');
.stApp, .stMarkdown, label, p {font-family: 'Cairo', Tahoma, sans-serif;}
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
.block-container {direction: rtl; text-align: right; max-width: 720px; padding-top: 2rem;}
.hero h1 {font-size: 3.4rem; font-weight: 900; color: #14A3A8; margin: 0; line-height: 1.2;}
.hero p {font-size: 1.25rem; color: #B9C6D6; margin: 0 0 1rem 0;}
.steps {display: flex; gap: 10px; margin: 1rem 0;}
.step {flex: 1; background: #16263D; border: 1px solid #24385A; border-radius: 14px; padding: 12px; text-align: center; font-size: 1rem;}
.step b {display: block; color: #14A3A8; font-size: 1.4rem;}
.note {background: #2B2415; border: 1px solid #E0A35A; border-radius: 12px; padding: 12px 16px; color: #F1E6D3; margin: 1rem 0; font-size: 0.95rem;}
.res {background: #16263D; border: 2px solid; border-radius: 18px; padding: 20px; margin-top: 1rem; text-align: center;}
.res .lab {font-size: 2.6rem; font-weight: 900; line-height: 1.2;}
.res .conf {font-size: 1.2rem; color: #E8EEF5; margin-top: 4px;}
.res .why {font-size: 0.95rem; color: #B9C6D6; margin-top: 8px;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def _prepare(path):
    import zipfile, tempfile
    out = os.path.join(tempfile.mkdtemp(), "best.keras")
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            inner = [n for n in z.namelist() if n.lower().endswith(".keras")]
            if inner:
                with z.open(inner[0]) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                return out
    shutil.copyfile(path, out)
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


def show_result(p_real):
    is_real = p_real > 0.5
    conf = p_real if is_real else 1 - p_real
    color = "#14A3A8" if is_real else "#E0A35A"
    label = "حقيقية" if is_real else "مزيفة"
    if is_real:
        why = "لم تُرصد مؤشرات التزييف التي تعلّمها النموذج (من نوع StyleGAN)."
    else:
        why = "رُصدت مؤشرات تزييف شبيهة بما تعلّمه النموذج."
    html = (
        '<div class="res" style="border-color:' + color + '">'
        '<div class="lab" style="color:' + color + '">' + label + '</div>'
        '<div class="conf">درجة الثقة <span dir="ltr">' + str(round(conf * 100, 1)) + '%</span></div>'
        '<div class="why">' + why + '</div>'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


st.markdown(
    '<div class="hero"><h1>🔍 بصيرة</h1><p>كاشف التزييف العميق للوجوه</p></div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="steps">'
    '<div class="step"><b>1</b>ارفع صورة وجه</div>'
    '<div class="step"><b>2</b>انتظر التحليل</div>'
    '<div class="step"><b>3</b>شوف النتيجة</div>'
    '</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="note">النموذج متدرّب على وجوه مزيفة بنوع واحد (StyleGAN)، '
    'ودقته بتقل على أنواع تزييف تانية. النتيجة مؤشر مش حكم نهائي.</div>',
    unsafe_allow_html=True,
)

f = st.file_uploader(
    "ارفع صورة وجه (الأفضل وجه واضح من الأمام)",
    type=["jpg", "jpeg", "png", "webp"],
)
if f:
    img = ImageOps.exif_transpose(Image.open(f))
    st.image(img, use_container_width=True)
    with st.spinner("جاري التحليل..."):
        p = p_real_image(img)
    show_result(p)
