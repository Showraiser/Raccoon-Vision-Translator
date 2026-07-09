"""
Raccoon Vision Translator — live demo
Standalone Streamlit app. Not the Docker submission itself — a lightweight
reimplementation of the same core logic (describe -> self-verify -> write
4 styled captions via Gemma 4 through Hugging Face Inference Providers),
built so anyone can click a link and see it work.

No environment variables or secrets needed — the visitor pastes their own
Hugging Face token directly in the UI. It's used only for the duration of
their session and never stored.
"""
import os
import re
import subprocess
import tempfile
import time
import base64
from io import BytesIO

import streamlit as st
import requests
from PIL import Image
from huggingface_hub import InferenceClient

MODEL_ID = "google/gemma-4-31B-it"
MAX_SIDE = 896

STYLE_PROMPTS = {
    "formal": (
        "Write a formal, professional, objective caption. Factual tone, no humor. "
        "Example of this WRITING STYLE only (unrelated content — do not reuse or "
        "reference this sentence, it exists only to show you the tone): "
        "'The subject proceeds through the marked route without deviation.'"
    ),
    "sarcastic": (
        "Write a sarcastic caption — dry, ironic, lightly mocking, grounded in the "
        "SPECIFIC action described, not generic. "
        "Example of this WRITING STYLE only (unrelated content — do not reuse or "
        "reference this sentence, it exists only to show you the tone): "
        "'The pigeon surveys its kingdom of one park bench with the confidence of a landlord.'"
    ),
    "humorous_tech": (
        "Write a funny caption using technology/programming references or metaphors. "
        "Example of this WRITING STYLE only (unrelated content — do not reuse or "
        "reference this sentence, it exists only to show you the tone): "
        "'404: graceful landing not found.'"
    ),
    "humorous_non_tech": (
        "Write a funny, everyday-humor caption — no technical jargon, relatable and "
        "light-hearted. "
        "Example of this WRITING STYLE only (unrelated content — do not reuse or "
        "reference this sentence, it exists only to show you the tone): "
        "'Confidence level: main character. Execution level: blooper reel.'"
    ),
}
STYLE_LABELS = {
    "formal": "Formal",
    "sarcastic": "Sarcastic",
    "humorous_tech": "Tech humor",
    "humorous_non_tech": "Casual humor",
}


def resolve_drive_link(url: str) -> str:
    m = re.search(r"drive\.google\.com/file/d/([a-zA-Z0-9_-]+)", url)
    if m:
        return f"https://drive.google.com/uc?export=download&id={m.group(1)}"
    return url


def download_video(url: str, dest_path: str):
    url = resolve_drive_link(url)
    r = requests.get(url, stream=True, timeout=90)
    r.raise_for_status()
    with open(dest_path, "wb") as f:
        for chunk in r.iter_content(1 << 20):
            f.write(chunk)


def get_duration(video_path: str) -> float:
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration",
           "-of", "default=noprint_wrappers=1:nokey=1", video_path]
    return float(subprocess.check_output(cmd).decode().strip())


def extract_frames(video_path: str, out_dir: str, n_frames: int = 5):
    duration = get_duration(video_path)
    pad = duration * 0.05
    paths = []
    for i in range(n_frames):
        ts = pad + i * (duration - 2 * pad) / max(1, n_frames - 1)
        p = os.path.join(out_dir, f"f{i:02d}.jpg")
        subprocess.run(["ffmpeg", "-y", "-ss", str(ts), "-i", video_path,
                         "-frames:v", "1", "-q:v", "3", p, "-loglevel", "error"], check=True)
        paths.append(p)
    return paths


def image_to_data_url(path: str) -> str:
    img = Image.open(path).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def chat(client: InferenceClient, content_parts: list, max_tokens: int = 200, retries: int = 4) -> str:
    """Retries on transient errors (like 429 Too Many Requests) with
    exponential backoff — this is a live demo, a single busy moment on
    the provider's end shouldn't break the whole run."""
    last_error = None
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=MODEL_ID,
                messages=[{"role": "user", "content": content_parts}],
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            last_error = e
            if attempt < retries - 1:
                wait = min(3 * (2 ** attempt), 20)
                time.sleep(wait)
    raise last_error


def describe_scene(client, frame_paths):
    content = [{"type": "image_url", "image_url": {"url": image_to_data_url(p)}} for p in frame_paths]
    content.append({"type": "text", "text": (
        "These are frames sampled across a short video clip, in order. "
        "Note the setting, the main subjects, the specific action or motion "
        "happening, and any readable on-screen text. Then write 2-4 dense, "
        "factual sentences. Be specific, don't generalize."
    )})
    return chat(client, content, max_tokens=200)


def verify_description(client, frame_paths, draft):
    content = [{"type": "image_url", "image_url": {"url": image_to_data_url(p)}} for p in frame_paths]
    content.append({"type": "text", "text": (
        f'Here is a draft description of these frames: "{draft}"\n\n'
        f"Check it against the actual frames. If accurate and specific, repeat it "
        f"unchanged. If anything is wrong or too generic, correct it. Output ONLY "
        f"the final description."
    )})
    return chat(client, content, max_tokens=150)


def write_caption(client, description, style, prior_captions):
    variety_note = ""
    if prior_captions:
        variety_note = (
            f"\n\nCaptions already written for this clip in other styles (for "
            f"reference — use a DIFFERENT sentence structure): " + " | ".join(prior_captions)
        )
    prompt = (
        f"{STYLE_PROMPTS[style]}\n\n"
        f"Here is a factual description of a video clip:\n{description}\n\n"
        f"Write ONE caption, 25 to 60 words. Written as if you personally watched it. "
        f"Never mention computer vision, models, detection, frames, or uncertainty — "
        f"just describe the scene confidently in the requested style. "
        f"Output ONLY the caption text.{variety_note}"
    )
    return chat(client, [{"type": "text", "text": prompt}], max_tokens=110)


# ---------------------------------------------------------------- UI ----

st.set_page_config(page_title="Raccoon Vision Translator", page_icon="🦝", layout="centered")

GLASS_CSS = """
<style>
.stApp {
    background: radial-gradient(circle at 20% 15%, #2a2f5c 0%, #14172e 45%, #0a0c1c 100%);
}
h1, h2, h3, p, span, label, .stMarkdown { color: #EDEFFA !important; }

.raccoon-hero {
    text-align: center;
    padding: 1.6rem 1rem 1.2rem;
    margin-bottom: 1.2rem;
    border-radius: 20px;
    background: rgba(255, 255, 255, 0.05);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(244, 168, 54, 0.25);
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.35);
}
.raccoon-hero h1 {
    font-size: 2.1rem;
    margin: 0;
    background: linear-gradient(90deg, #F4A836, #F9D28B);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
}
.raccoon-hero p {
    color: #C9CCE6 !important;
    font-style: italic;
    margin-top: 0.4rem;
    font-size: 0.95rem;
}

div[data-testid="stExpander"], div[data-testid="stFileUploaderDropzone"],
div[data-testid="stTextInput"] > div, div[data-testid="stTextArea"] > div,
div[data-testid="stRadio"], div[data-testid="stMultiSelect"] > div {
    background: rgba(255, 255, 255, 0.06) !important;
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 14px !important;
}

.stButton > button {
    background: linear-gradient(90deg, #F4A836, #E08A2E);
    color: #14172e;
    font-weight: 700;
    border: none;
    border-radius: 14px;
    padding: 0.6rem 1.4rem;
    box-shadow: 0 4px 18px rgba(244, 168, 54, 0.35);
    transition: transform 0.15s ease;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 22px rgba(244, 168, 54, 0.5);
}

.caption-card {
    background: rgba(255, 255, 255, 0.06);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 16px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.9rem;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.25);
}
.caption-card .style-label {
    color: #F4A836 !important;
    font-weight: 700;
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 0.35rem;
}
.caption-card .caption-text {
    color: #EDEFFA !important;
    font-size: 1rem;
    line-height: 1.55;
}
</style>
"""
st.markdown(GLASS_CSS, unsafe_allow_html=True)

st.markdown(
    """
    <div class="raccoon-hero">
        <h1>🦝 Raccoon Vision Translator</h1>
        <p>Four voices, one video — multi-style captioning built on Gemma 4</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("How this works"):
    st.write(
        "Upload a clip or paste a link. Gemma 4 looks at the sampled frames, "
        "writes a description, double-checks it against the frames a second "
        "time, then writes four differently-styled captions from that one "
        "verified description. Your Hugging Face key is used only for this "
        "session — nothing is stored."
    )

hf_token = st.text_input(
    "Paste your Hugging Face token",
    type="password",
    help="Get one free at huggingface.co/settings/tokens — needs 'Make calls to Inference Providers' permission.",
)

st.write("")
input_mode = st.radio("Video source", ["Upload a file", "Paste a link"], horizontal=True)

video_bytes = None
video_url = None
if input_mode == "Upload a file":
    uploaded = st.file_uploader("Choose a video file", type=["mp4", "mov", "webm", "m4v"])
    if uploaded:
        video_bytes = uploaded.read()
else:
    video_url = st.text_input("Video URL (direct link or Google Drive share link)")

selected_styles = st.multiselect(
    "Styles to generate",
    options=list(STYLE_PROMPTS.keys()),
    default=list(STYLE_PROMPTS.keys()),
    format_func=lambda s: STYLE_LABELS[s],
)

go = st.button("Generate captions", type="primary", disabled=not hf_token)
if not hf_token:
    st.info("Paste a Hugging Face token above to run the demo.")

if go:
    if not video_bytes and not video_url:
        st.error("Upload a file or paste a link first.")
        st.stop()
    if not selected_styles:
        st.error("Pick at least one style.")
        st.stop()

    with tempfile.TemporaryDirectory() as tmp:
        video_path = os.path.join(tmp, "clip.mp4")
        try:
            with st.spinner("Getting the video..."):
                if video_bytes:
                    with open(video_path, "wb") as f:
                        f.write(video_bytes)
                else:
                    download_video(video_url, video_path)

            with st.spinner("Sampling frames..."):
                frame_paths = extract_frames(video_path, tmp, n_frames=5)

            client = InferenceClient(token=hf_token)

            with st.spinner("Gemma 4 is describing the scene..."):
                draft = describe_scene(client, frame_paths)
            with st.spinner("Double-checking against the frames..."):
                description = verify_description(client, frame_paths, draft)

            with st.expander("Grounding description (what the styles are written from)"):
                st.write(description)

            st.subheader("Captions")
            captions = []
            for style in selected_styles:
                with st.spinner(f"Writing {STYLE_LABELS[style]}..."):
                    cap = write_caption(client, description, style, captions)
                    captions.append(cap)
                st.markdown(
                    f"""<div class="caption-card">
                        <div class="style-label">{STYLE_LABELS[style]}</div>
                        <div class="caption-text">{cap}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )

        except Exception as e:
            st.error(f"Something went wrong: {e}")
