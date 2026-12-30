import spaces  # muss vor torch importiert werden (ZeroGPU)

import math
import os
import random
import re
import tempfile

import cv2
import gradio as gr
import numpy as np
import torch
from diffusers import FlowMatchEulerDiscreteScheduler, QwenImageEditPlusPipeline
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps
from transformers import pipeline as hf_pipeline

MAX_SEED = np.iinfo(np.int32).max
NSFW_THRESHOLD = 0.5

# ---------------------------------------------------------------------------
# Modelle laden
# ---------------------------------------------------------------------------
# Scheduler-Einstellungen für die 4-Schritt-Lightning-LoRA (aus Qwen-Image-Lightning)
scheduler = FlowMatchEulerDiscreteScheduler.from_config(
    {
        "base_image_seq_len": 256,
        "base_shift": math.log(3),
        "invert_sigmas": False,
        "max_image_seq_len": 8192,
        "max_shift": math.log(3),
        "num_train_timesteps": 1000,
        "shift": 1.0,
        "shift_terminal": None,
        "stochastic_sampling": False,
        "time_shift_type": "exponential",
        "use_beta_sigmas": False,
        "use_dynamic_shifting": True,
        "use_exponential_sigmas": False,
        "use_karras_sigmas": False,
    }
)

pipe = QwenImageEditPlusPipeline.from_pretrained(
    "Qwen/Qwen-Image-Edit-2511", scheduler=scheduler, torch_dtype=torch.bfloat16
)
pipe.load_lora_weights(
    "lightx2v/Qwen-Image-Edit-2511-Lightning",
    weight_name="Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
)
pipe.fuse_lora()
pipe.unload_lora_weights()
pipe.to("cuda")

# Filter gegen explizite Bilder (läuft auf der CPU)
nsfw_classifier = hf_pipeline(
    "image-classification", model="Falconsai/nsfw_image_detection", device="cpu"
)

# Gesichtserkennung (YuNet, CPU)
_yunet_path = hf_hub_download(
    "opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx"
)
face_detector = cv2.FaceDetectorYN.create(_yunet_path, "", (320, 320), 0.6, 0.3, 5000)

# ---------------------------------------------------------------------------
# Stil-Vorlagen
# ---------------------------------------------------------------------------
STYLES = {
    "Kein Stil (nur Kleidung & Szene)": "",
    "Fotorealistisch": "photorealistic, natural lighting, sharp details",
    "Kino / Film-Look": "cinematic movie still, anamorphic lens, teal and orange color grading, subtle film grain",
    "Fantasy": "epic high-fantasy art style, painterly details, dramatic magical lighting",
    "Sci-Fi": "futuristic science-fiction look, sleek high-tech materials, cool blue lighting",
    "Cyberpunk": "cyberpunk style, rainy neon-lit city, pink and cyan glow",
    "Videospiel (3D-Render)": "high-end video game 3D render, detailed PBR textures, dramatic rim light",
    "Film Noir": "black-and-white 1940s film noir, hard shadows, venetian blind light",
    "Mittelalter / Historisch": "medieval historical setting, candlelight, oil painting look",
    "Comic": "western comic book illustration, bold ink outlines, halftone shading",
}

# Begriffe, die in diesem Werkzeug nicht erlaubt sind (explizit / Minderjährige)
BLOCKED_TERMS = [
    r"nackt", r"nude", r"naked", r"nsfw", r"porn", r"porno", r"sex", r"topless",
    r"oben ?ohne", r"nipple", r"nippel", r"genital", r"penis", r"vagina", r"pussy",
    r"cock", r"boobs", r"titten", r"brüste? frei", r"undress", r"ausziehen",
    r"lingerie", r"dessous", r"see.?through", r"durchsichtig", r"erotic", r"erotisch",
    r"kinder", r"kindlich", r"kleinkind", r"child", r"kid", r"teen", r"minderjährig", r"underage",
    r"schulmädchen", r"schoolgirl", r"loli", r"jung aussehend", r"young.?looking",
    r"mädchen", r"junge\b", r"girl", r"boy",
]
_blocked_re = re.compile(r"\b(" + "|".join(BLOCKED_TERMS) + r")", re.IGNORECASE)

BLOCK_MSG = (
    "Diese Anfrage ist hier nicht erlaubt. Die App erzeugt nur nicht-explizite Bilder "
    "von Erwachsenen."
)


# ---------------------------------------------------------------------------
# Hilfsfunktionen
# ---------------------------------------------------------------------------
def nsfw_score(img: Image.Image) -> float:
    for r in nsfw_classifier(img.convert("RGB")):
        if r["label"].lower() == "nsfw":
            return float(r["score"])
    return 0.0


def target_size(img: Image.Image, megapixels: float = 1.0) -> tuple[int, int]:
    w, h = img.size
    scale = math.sqrt(megapixels * 1024 * 1024 / (w * h))
    return max(256, int(w * scale) // 16 * 16), max(256, int(h * scale) // 16 * 16)


def detect_faces(img: Image.Image) -> list[tuple[int, int, int, int]]:
    arr = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
    h, w = arr.shape[:2]
    face_detector.setInputSize((w, h))
    _, faces = face_detector.detect(arr)
    boxes = []
    if faces is not None:
        for f in faces:
            x, y, fw, fh = [int(v) for v in f[:4]]
            boxes.append((x, y, fw, fh))
    return boxes


def anonymize(img: Image.Image, mode: str) -> tuple[Image.Image, int]:
    if mode == "Aus":
        return img, 0
    boxes = detect_faces(img)
    arr = np.array(img.convert("RGB"))
    H, W = arr.shape[:2]
    for x, y, fw, fh in boxes:
        # Großzügiger Rand, damit Haaransatz, Kinn und Ohren mit abgedeckt sind
        pad_w, pad_h = int(fw * 0.35), int(fh * 0.45)
        x0, y0 = max(0, x - pad_w), max(0, y - pad_h)
        x1, y1 = min(W, x + fw + pad_w), min(H, y + fh + pad_h)
        region = arr[y0:y1, x0:x1]
        if region.size == 0:
            continue
        if mode == "Verpixeln":
            small = cv2.resize(region, (8, 8), interpolation=cv2.INTER_LINEAR)
            region = cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
        elif mode == "Weichzeichnen":
            k = max(31, ((x1 - x0) // 2) | 1)
            region = cv2.GaussianBlur(region, (k, k), 0)
            region = cv2.GaussianBlur(region, (k, k), 0)
        else:  # Schwarzer Balken
            region = np.zeros_like(region)
        arr[y0:y1, x0:x1] = region
    return Image.fromarray(arr), len(boxes)


def build_prompt(outfit: str, scene: str, style: str, extra: str) -> str:
    parts = []
    if outfit.strip():
        parts.append(f"Change the person's clothing to: {outfit.strip()}.")
    if scene.strip():
        parts.append(f"Replace the background and setting with: {scene.strip()}.")
    style_text = STYLES.get(style, "")
    if style_text:
        parts.append(f"Render the whole image in this style: {style_text}.")
    if extra.strip():
        parts.append(extra.strip())
    parts.append(
        "Keep the person's pose, body shape and proportions unchanged. "
        "The person is a fully clothed adult."
    )
    return " ".join(parts)


def save_clean_png(img: Image.Image) -> str:
    """Speichert ein PNG ohne Metadaten (kein EXIF, kein GPS)."""
    clean = Image.new("RGB", img.size)
    clean.putdata(list(img.convert("RGB").getdata()))
    fd, path = tempfile.mkstemp(suffix=".png", prefix="bild_")
    os.close(fd)
    clean.save(path, format="PNG")
    return path


# ---------------------------------------------------------------------------
# Hauptfunktion
# ---------------------------------------------------------------------------
def _edit_on_gpu(img: Image.Image, prompt: str, seed: int) -> Image.Image:
    width, height = target_size(img)
    return pipe(
        image=[img],
        prompt=prompt,
        negative_prompt=" ",
        width=width,
        height=height,
        num_inference_steps=4,
        true_cfg_scale=1.0,
        generator=torch.Generator(device="cuda").manual_seed(seed),
    ).images[0]


@spaces.GPU(duration=60, size="xlarge")
def edit(
    image: Image.Image | None,
    outfit: str,
    scene: str,
    style: str,
    extra: str,
    face_mode: str,
    consent: bool,
    progress=gr.Progress(track_tqdm=True),
):
    """Ändert Kleidung, Szene und Stil eines Fotos und anonymisiert danach das Gesicht.

    Args:
        image: Das Foto, das bearbeitet werden soll.
        outfit: Neue Kleidung bzw. Kostüm, z. B. "silberne Elfen-Rüstung".
        scene: Neue Szene bzw. neuer Hintergrund, z. B. "Burg bei Nacht".
        style: Name einer Stil-Vorlage.
        extra: Weitere Wünsche (optional).
        face_mode: "Verpixeln", "Weichzeichnen", "Schwarzer Balken" oder "Aus".
        consent: Bestätigung, dass die Person volljährig ist und zugestimmt hat.

    Returns:
        Das bearbeitete Bild als Datei ohne Metadaten und ein Statushinweis.
    """
    if image is None:
        raise gr.Error("Bitte lade zuerst ein Foto hoch.")
    if not consent:
        raise gr.Error("Bitte bestätige zuerst das Kästchen zu Alter und Zustimmung.")
    if not (outfit.strip() or scene.strip() or STYLES.get(style) or extra.strip()):
        raise gr.Error("Bitte beschreibe Kleidung, Szene oder wähle einen Stil.")

    if _blocked_re.search(" ".join([outfit, scene, extra])):
        raise gr.Error(BLOCK_MSG)

    img = ImageOps.exif_transpose(image).convert("RGB")
    if nsfw_score(img) > NSFW_THRESHOLD:
        raise gr.Error("Das hochgeladene Bild wurde als explizit erkannt. " + BLOCK_MSG)

    prompt = build_prompt(outfit, scene, style, extra)
    seed = random.randint(0, MAX_SEED)
    result = _edit_on_gpu(img, prompt, seed)

    if nsfw_score(result) > NSFW_THRESHOLD:
        raise gr.Error("Das Ergebnis wurde als explizit erkannt und verworfen. Bitte ändere die Beschreibung.")

    result, n_faces = anonymize(result, face_mode)
    path = save_clean_png(result)

    if face_mode == "Aus":
        status = "Fertig. Gesichtsschutz ist ausgeschaltet."
    elif n_faces == 0:
        status = (
            "⚠️ Fertig, aber es wurde **kein Gesicht erkannt**. "
            "Bitte prüfe das Bild selbst, bevor du es veröffentlichst."
        )
    else:
        status = f"✅ Fertig. {n_faces} Gesicht(er) anonymisiert. Metadaten wurden entfernt."
    return path, status


# ---------------------------------------------------------------------------
# Oberfläche
# ---------------------------------------------------------------------------
CSS = """
#wrap { max-width: 720px; margin: 0 auto; }
#go { font-size: 1.1rem; }
"""

with gr.Blocks(title="Faceless Style Editor") as demo:
    with gr.Column(elem_id="wrap"):
        gr.Markdown(
            "# 🎭 Faceless Style Editor\n"
            "Lade ein Foto hoch, beschreibe **Kleidung**, **Szene** und **Stil** – "
            "das Gesicht wird danach automatisch unkenntlich gemacht und alle "
            "Metadaten (EXIF, GPS) werden entfernt.\n\n"
            "_Englische Beschreibungen funktionieren meist am besten._"
        )
        image_in = gr.Image(label="Dein Foto", type="pil", sources=["upload", "clipboard"])
        outfit = gr.Textbox(label="Kleidung / Kostüm", placeholder="z. B. silver elven armor with a long green cape")
        scene = gr.Textbox(label="Szene / Hintergrund", placeholder="z. B. ancient castle hall at night, torches on the walls")
        style = gr.Dropdown(label="Stil", choices=list(STYLES), value="Kino / Film-Look")
        with gr.Accordion("Mehr Optionen", open=False):
            extra = gr.Textbox(label="Weitere Wünsche", placeholder="z. B. add soft fog, warm candle light")
            face_mode = gr.Radio(
                label="Gesichtsschutz",
                choices=["Verpixeln", "Weichzeichnen", "Schwarzer Balken", "Aus"],
                value="Verpixeln",
            )
        consent = gr.Checkbox(
            label="Ich bestätige: Alle abgebildeten Personen sind volljährig, und ich bin die "
            "Person auf dem Foto oder habe ihre Zustimmung."
        )
        go = gr.Button("✨ Bild bearbeiten", variant="primary", elem_id="go")
        image_out = gr.Image(label="Ergebnis (ohne Metadaten)", type="filepath", interactive=False)
        status = gr.Markdown()
        gr.Markdown(
            "<small>Explizite Inhalte werden blockiert. Die Gesichtserkennung findet nicht "
            "immer jedes Gesicht – prüfe das Ergebnis vor dem Veröffentlichen.</small>"
        )

    go.click(
        edit,
        inputs=[image_in, outfit, scene, style, extra, face_mode, consent],
        outputs=[image_out, status],
    )

demo.queue(max_size=10).launch(css=CSS, theme=gr.themes.Soft(), mcp_server=False)
