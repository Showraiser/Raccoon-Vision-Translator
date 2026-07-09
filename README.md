# Raccoon Vision Translator — Live Demo

Four voices, one video. Paste a clip, get four captions — formal,
sarcastic, tech humor, casual humor — all grounded in the same
self-verified scene description, written by Gemma 4 through Hugging
Face Inference Providers.

This is a standalone demo app, separate from the Docker submission. It's
a lightweight reimplementation of the same core logic (describe -> verify
-> write 4 styles), built so anyone can try it in a browser with no setup.

No environment variables or secrets required — paste your own free
Hugging Face token directly in the app. It's used only for your session
and never stored anywhere.

## Deploy on Streamlit Community Cloud (free)

1. Push this repo to GitHub (public).
2. Go to https://share.streamlit.io -> sign in with GitHub -> **New app**.
3. Repository: this repo. Branch: main. Main file path: `app.py`.
4. Deploy. First build takes a couple of minutes (installs ffmpeg + deps).
5. Share the resulting `*.streamlit.app` link — no secrets setup needed on
   your end, since every visitor pastes their own token.

## Get a free Hugging Face token

huggingface.co/settings/tokens -> New token -> fine-grained -> check only
**"Make calls to Inference Providers"** -> Create.
