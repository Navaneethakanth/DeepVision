import io
import os
import time
import keras
import numpy as np
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image, ImageFilter
from tensorflow.keras import layers, models

# --- Page Configuration ---
st.set_page_config(
    page_title="DeepVision — AI Image Detector",
    page_icon="🔍",
    layout="wide",
)

MODEL_PATH = "dual_stream_scratch.keras"
DEFAULT_THRESHOLD = 0.5314


# --- 1. Register Custom Layers (Exact Match to Saved Model) ---
@keras.saving.register_keras_serializable(package="DeepVision")
class FFTLogMagnitudeLayer(layers.Layer):
    def __init__(self, eps=1e-6, **kwargs):
        super().__init__(**kwargs)
        self.eps = eps

    def call(self, inputs):
        x = tf.cast(inputs, tf.float32) / 255.0
        x = tf.transpose(x, perm=[0, 3, 1, 2])
        fft = tf.signal.fft2d(tf.cast(x, tf.complex64))
        fft_shifted = tf.signal.fftshift(fft, axes=[-2, -1])
        log_mag = tf.math.log(tf.abs(fft_shifted) + self.eps)

        mean = tf.reduce_mean(log_mag, axis=[-2, -1], keepdims=True)
        std = tf.math.reduce_std(log_mag, axis=[-2, -1], keepdims=True) + self.eps
        log_mag = (log_mag - mean) / std
        return tf.transpose(log_mag, perm=[0, 2, 3, 1])

    def get_config(self):
        config = super().get_config()
        config.update({"eps": self.eps})
        return config


@keras.saving.register_keras_serializable(package="DeepVision")
class CalibratedDualFusion(layers.Layer):
    def __init__(self, freq_weight=0.60, **kwargs):
        super().__init__(**kwargs)
        self.freq_weight = freq_weight

    def call(self, inputs):
        s_logit, f_logit = inputs
        p_s = tf.sigmoid(tf.cast(s_logit, tf.float32))
        p_f = tf.sigmoid(tf.cast(f_logit, tf.float32))
        p_fused = (1.0 - self.freq_weight) * p_s + self.freq_weight * p_f
        p_fused = tf.clip_by_value(p_fused, 1e-6, 1.0 - 1e-6)
        return tf.math.log(p_fused / (1.0 - p_fused))

    def get_config(self):
        config = super().get_config()
        config.update({"freq_weight": self.freq_weight})
        return config


# --- 2. Load Model & Build Grad-CAM / Branch Extractors ---
@st.cache_resource
def load_deepvision_bundle(model_path: str):
    custom_objs = {
        "FFTLogMagnitudeLayer": FFTLogMagnitudeLayer,
        "CalibratedDualFusion": CalibratedDualFusion,
    }
    dual_model = tf.keras.models.load_model(
        model_path, custom_objects=custom_objs, compile=False
    )
    spatial_sub = dual_model.get_layer("Spatial_Scratch")
    freq_sub = dual_model.get_layer("Frequency_Scratch")

    grad_model = models.Model(
        inputs=spatial_sub.inputs,
        outputs=[spatial_sub.get_layer("spatial_b4_out").output, spatial_sub.output],
    )
    return dual_model, spatial_sub, freq_sub, grad_model


# --- 3. Image Processing & Visual Explanations ---
def apply_degradations(pil_img: Image.Image, jpeg_q: int, blur_r: float, scale: float) -> Image.Image:
    img = pil_img.convert("RGB")
    if scale < 1.0:
        w, h = img.size
        small = img.resize(
            (max(32, int(w * scale)), max(32, int(h * scale))), Image.BILINEAR
        )
        img = small.resize((w, h), Image.BILINEAR)
    if blur_r > 0.0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_r))
    if jpeg_q < 100:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=int(jpeg_q))
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
    return img


def compute_gradcam(img_tensor: tf.Tensor, grad_model) -> np.ndarray:
    with tf.GradientTape() as tape:
        conv_outputs, logits = grad_model(img_tensor, training=False)
        score = logits[:, 0] if logits[0, 0] >= 0 else -logits[:, 0]
    grads = tape.gradient(score, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.squeeze(conv_outputs[0] @ pooled_grads[..., tf.newaxis])
    heatmap = tf.maximum(heatmap, 0.0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def overlay_heatmap(pil_img: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> Image.Image:
    img_resized = pil_img.resize((256, 256))
    img_np = np.array(img_resized, dtype=np.float32)
    jet = plt.colormaps["jet"]
    colored = Image.fromarray((jet(heatmap)[:, :, :3] * 255).astype(np.uint8)).resize((256, 256))
    blended = (1.0 - alpha) * img_np + alpha * np.array(colored, dtype=np.float32)
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))


def compute_fft_visual(pil_img: Image.Image) -> np.ndarray:
    gray = np.array(pil_img.convert("L").resize((256, 256)), dtype=np.float32)
    mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray))))
    mag = (mag - mag.min()) / (mag.max() - mag.min() + 1e-8)
    return (mag * 255).astype(np.uint8)


# --- 4. Sidebar Controls ---
st.sidebar.title("⚙️ Stress-Test Controls")
st.sidebar.markdown("Simulate real-world social media degradations before inference:")

jpeg_quality = st.sidebar.slider("JPEG Compression Quality", 30, 100, 100, step=5)
blur_radius = st.sidebar.slider("Gaussian Blur Radius", 0.0, 4.0, 0.0, step=0.5)
resize_scale = st.sidebar.slider("Downscale Factor", 0.3, 1.0, 1.0, step=0.1)
st.sidebar.divider()
threshold = st.sidebar.slider("Decision Threshold", 0.10, 0.90, DEFAULT_THRESHOLD, step=0.01)

# --- 5. Main UI ---
st.title("🔍 DeepVision: Dual-Stream AI Image Detector")
st.caption("100% From-Scratch Spatial + 2D FFT Residual CNN with Calibrated Probability Fusion")

if not os.path.exists(MODEL_PATH):
    st.error(f"Model file `{MODEL_PATH}` not found in the current directory. Place it next to `app.py` and refresh.")
    st.stop()

with st.spinner("Loading DeepVision model..."):
    dual_model, spatial_sub, freq_sub, grad_model = load_deepvision_bundle(MODEL_PATH)

uploaded_file = st.file_uploader(
    "Upload an image to verify (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:
    raw_img = Image.open(uploaded_file).convert("RGB")
    eval_img = apply_degradations(raw_img, jpeg_quality, blur_radius, resize_scale)

    model_input = tf.convert_to_tensor(
        np.expand_dims(np.array(eval_img.resize((256, 256)), dtype=np.float32), axis=0)
    )

    # Run inference
    t0 = time.perf_counter()
    fused_logit = float(dual_model(model_input, training=False).numpy()[0][0])
    latency_ms = (time.perf_counter() - t0) * 1000.0

    spatial_logit = float(spatial_sub(model_input, training=False).numpy()[0][0])
    freq_logit = float(freq_sub(model_input, training=False).numpy()[0][0])

    prob_fused = float(tf.sigmoid(fused_logit).numpy())
    prob_spatial = float(tf.sigmoid(spatial_logit).numpy())
    prob_freq = float(tf.sigmoid(freq_logit).numpy())

    is_fake = prob_fused >= threshold
    confidence = prob_fused if is_fake else (1.0 - prob_fused)

    # Verdict Banner
    if is_fake:
        st.error(f"### 🤖 Verdict: AI-GENERATED  ({confidence * 100:.1f}% Confidence)")
    else:
        st.success(f"### 📷 Verdict: AUTHENTIC PHOTO  ({confidence * 100:.1f}% Confidence)")

    # Key Metrics Row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Dual-Stream AI Prob", f"{prob_fused * 100:.1f}%")
    m2.metric("Spatial Stream Prob", f"{prob_spatial * 100:.1f}%")
    m3.metric("Frequency Stream Prob", f"{prob_freq * 100:.1f}%")
    m4.metric("Inference Latency", f"{latency_ms:.1f} ms")

    st.divider()

    # Visual Explanations
    heatmap = compute_gradcam(model_input, grad_model)
    gradcam_img = overlay_heatmap(eval_img, heatmap)
    fft_img = compute_fft_visual(eval_img)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("1. Evaluated Image")
        st.image(eval_img, use_container_width=True)
    with c2:
        st.subheader("2. Grad-CAM Spatial Map")
        st.image(gradcam_img, use_container_width=True)
    with c3:
        st.subheader("3. 2D FFT Spectrum")
        st.image(fft_img, use_container_width=True)
else:
    st.info("Upload an image above to run DeepVision detection and inspect Spatial + Frequency explanations.")