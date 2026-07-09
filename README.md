# 🦝 Raccoon Vision Translator

Four voices, one video. Paste a clip and get back four captions — formal, sarcastic, tech humor, and casual humor — all grounded in the same fact-checked description of what's actually happening in the scene.

**[Try it live →](https://raccoon-vision-translator.streamlit.app/)**

Built for the AMD Developer Hackathon: ACT II, Video Captioning track.

---

## What it does

Give it a video clip and it writes four differently-toned captions:

| Style | What it sounds like |
|---|---|
| **Formal** | Precise, factual, objective |
| **Sarcastic** | Dry, ironic, lightly mocking |
| **Tech humor** | Programming metaphors, real jokes |
| **Casual humor** | Relatable, everyday, no jargon |

All four come from the same grounding description, so they're describing the same real moment — just in different voices, not four different guesses.

## How it works

1. A handful of frames get sampled from the clip
2. Gemma 4 looks at those frames and writes a factual description
3. It checks its own draft against the same frames a second time and fixes anything wrong or too generic
4. That verified description gets cached and reused to write all four styles — each one aware of what the others already wrote, so they don't collapse into the same sentence with different adjectives swapped in

Everything runs through Gemma 4 via Hugging Face's Inference Providers — no local model weights, no GPU required to run this demo.

## Try it yourself

No setup needed on your end. Open the [live demo](https://raccoon-vision-translator.streamlit.app/), paste a free Hugging Face token (get one at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) — only needs "Make calls to Inference Providers" permission), upload a clip or paste a link, and go. Your token is used only for that session and never stored.

## Tech stack

- **Gemma 4** (31B) — the model doing the seeing and the writing
- **Hugging Face Inference Providers** — how it's called, no local weights
- **Streamlit** — this demo's frontend
- **ffmpeg** — frame extraction

## Running locally

```bash
git clone https://github.com/Showraiser/Raccoon-Vision-Translator.git
cd Raccoon-Vision-Translator
pip install -r requirements.txt
streamlit run app.py
```

## Team

Built by [Showraiser](https://github.com/Showraiser) and [karthik26-Thalari](https://github.com/karthik26-Thalari).
