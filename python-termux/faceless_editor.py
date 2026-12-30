#!/usr/bin/env python3
"""
Faceless Style Editor – Python-Version fürs Handy (Pydroid 3 oder Termux).

Ändert Kleidung, Szene und Stil eines Fotos über den öffentlichen
Hugging Face Space "black-forest-labs/FLUX.1-Kontext-Dev" und macht das
Gesicht vor und nach der Bearbeitung unkenntlich. Das Ergebnis wird als PNG
ohne Metadaten (kein EXIF, kein GPS) gespeichert.

Installation in Termux (jede Zeile einzeln eingeben):
  pkg install python python-pillow
  termux-setup-storage
  (optional, für automatische Gesichtserkennung: pkg install x11-repo opencv-python)

Pydroid 3: Menü → Pip → "pillow" und "opencv-python" installieren.

Start:
  python faceless_editor.py
  python faceless_editor.py /sdcard/DCIM/Camera/foto.jpg

Optional für mehr Bearbeitungen pro Tag: einen Hugging Face Token (Typ "Read")
in die Datei ~/.faceless_token schreiben oder als Umgebungsvariable HF_TOKEN setzen.
"""

import os
import re
import sys
import time
import tempfile
import json
import uuid
import urllib.error
import urllib.request
from pathlib import Path

try:
    from PIL import Image, ImageFilter, ImageOps
except ImportError:
    sys.exit("Fehlendes Paket: Pillow. Termux:  pkg install python-pillow")

# OpenCV ist optional: ohne OpenCV markierst du die Gesichtsposition selbst.
try:
    import cv2
    import numpy as np
    HAVE_CV2 = hasattr(cv2, "FaceDetectorYN") or hasattr(cv2, "CascadeClassifier")
except ImportError:
    HAVE_CV2 = False

UPSTREAM = "black-forest-labs/FLUX.1-Kontext-Dev"
SPACE_URL = "https://black-forest-labs-flux-1-kontext-dev.hf.space/gradio_api"
MAX_PIXELS = 1024 * 1024
YUNET_URL = (
    "https://huggingface.co/opencv/face_detection_yunet/resolve/main/"
    "face_detection_yunet_2023mar.onnx"
)
APP_DIR = Path.home() / ".faceless_editor"

STYLES = [
    ("Kein Stil (nur Kleidung & Szene)", ""),
    ("Fotorealistisch", "photorealistic, natural lighting, sharp details"),
    ("Kino / Film-Look", "cinematic movie still, anamorphic lens, teal and orange color grading, subtle film grain"),
    ("Fantasy", "epic high-fantasy art style, painterly details, dramatic magical lighting"),
    ("Sci-Fi", "futuristic science-fiction look, sleek high-tech materials, cool blue lighting"),
    ("Cyberpunk", "cyberpunk style, rainy neon-lit city, pink and cyan glow"),
    ("Videospiel (3D-Render)", "high-end video game 3D render, detailed PBR textures, dramatic rim light"),
    ("Film Noir", "black-and-white 1940s film noir, hard shadows, venetian blind light"),
    ("Mittelalter / Historisch", "medieval historical setting, candlelight, oil painting look"),
    ("Comic", "western comic book illustration, bold ink outlines, halftone shading"),
]

FACE_MODES = [("Verpixeln", "pixel"), ("Weichzeichnen", "blur"), ("Schwarzer Balken", "bar"), ("Aus", "off")]

BLOCKED = [
    "nackt", "nude", "naked", "nsfw", "porn", "sex", "topless", r"oben ?ohne", "nipple", "nippel",
    "genital", "penis", "vagina", "pussy", "cock", "boobs", "titten", "undress", "ausziehen",
    "lingerie", "dessous", r"see.?through", "durchsichtig", "erotic", "erotisch", "kinder",
    "kindlich", "kleinkind", "child", "kid", "teen", "minderjährig", "underage", "schulmädchen",
    "schoolgirl", "loli", "jung aussehend", r"young.?looking", "mädchen", r"junge\b", "girl", "boy",
]
BLOCKED_RE = re.compile(r"(^|[^\w])(" + "|".join(BLOCKED) + ")", re.IGNORECASE)
BLOCK_MSG = "Diese Anfrage ist nicht erlaubt. Das Programm erzeugt nur nicht-explizite Bilder von Erwachsenen."


# ---------------------------------------------------------------------------
# Gesichtserkennung
# ---------------------------------------------------------------------------
class FaceFinder:
    """YuNet (genau, findet auch kleine Gesichter); Haar-Cascade als Ersatz."""

    def __init__(self):
        self.yunet = None
        self.haar = None
        try:
            model = APP_DIR / "yunet.onnx"
            if not model.exists():
                APP_DIR.mkdir(parents=True, exist_ok=True)
                print("Lade Gesichtserkennung herunter (230 KB)…")
                urllib.request.urlretrieve(YUNET_URL, model)
            self.yunet = cv2.FaceDetectorYN.create(str(model), "", (320, 320), 0.6, 0.3, 5000)
        except Exception as e:
            print(f"Hinweis: YuNet nicht verfügbar ({e}), nutze einfachere Erkennung.")
            self.haar = cv2.CascadeClassifier(
                os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
            )

    def _detect(self, bgr):
        h, w = bgr.shape[:2]
        if self.yunet is not None:
            self.yunet.setInputSize((w, h))
            _, faces = self.yunet.detect(bgr)
            return [] if faces is None else [tuple(int(v) for v in f[:4]) for f in faces]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        return [tuple(map(int, b)) for b in self.haar.detectMultiScale(gray, 1.1, 5, minSize=(20, 20))]

    def find(self, img: Image.Image):
        bgr = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
        boxes = list(self._detect(bgr))
        # Zusätzlich vergrößerte Ausschnitte prüfen, damit kleine Gesichter gefunden werden
        H, W = bgr.shape[:2]
        tw, th = W // 2, H // 2
        for iy in range(3):
            for ix in range(3):
                ox, oy = ix * tw // 2, iy * th // 2
                tile = cv2.resize(bgr[oy:oy + th, ox:ox + tw], (tw * 2, th * 2))
                for x, y, w, h in self._detect(tile):
                    boxes.append((ox + x // 2, oy + y // 2, w // 2, h // 2))
        return merge_boxes(boxes)


def merge_boxes(boxes):
    out = []
    for b in sorted(boxes, key=lambda b: -b[2] * b[3]):
        x, y, w, h = b
        dup = False
        for ox, oy, ow, oh in out:
            ix = max(0, min(x + w, ox + ow) - max(x, ox))
            iy = max(0, min(y + h, oy + oh) - max(y, oy))
            if ix * iy > 0.4 * min(w * h, ow * oh):
                dup = True
                break
        if not dup:
            out.append(b)
    return out


def obscure(img: Image.Image, box, mode):
    """Macht einen Bereich unkenntlich (nur Pillow, braucht kein OpenCV)."""
    W, H = img.size
    x, y, w, h = box
    x0, y0, x1, y1 = max(0, int(x)), max(0, int(y)), min(W, int(x + w)), min(H, int(y + h))
    if x1 - x0 < 2 or y1 - y0 < 2 or mode == "off":
        return
    region = img.crop((x0, y0, x1, y1))
    if mode == "pixel":
        small = region.resize((8, max(1, round(8 * (y1 - y0) / (x1 - x0)))), Image.BILINEAR)
        region = small.resize(region.size, Image.NEAREST)
    elif mode == "blur":
        r = max(12, (x1 - x0) // 5)
        region = region.filter(ImageFilter.GaussianBlur(r)).filter(ImageFilter.GaussianBlur(r))
    else:
        region = Image.new("RGB", region.size, "black")
    img.paste(region, (x0, y0))


# Manuelle Position (wenn OpenCV fehlt): Rasterfeld + Größe
POSITIONS = [
    ("oben links", (1 / 6, 1 / 6)), ("oben Mitte", (1 / 2, 1 / 6)), ("oben rechts", (5 / 6, 1 / 6)),
    ("Mitte links", (1 / 6, 1 / 2)), ("Mitte", (1 / 2, 1 / 2)), ("Mitte rechts", (5 / 6, 1 / 2)),
    ("unten links", (1 / 6, 5 / 6)), ("unten Mitte", (1 / 2, 5 / 6)), ("unten rechts", (5 / 6, 5 / 6)),
]
SIZES = [("klein (Ganzkörperfoto)", 0.14), ("mittel (Halbkörper)", 0.28), ("groß (Selfie / Porträt)", 0.5)]


def manual_box(img: Image.Image, pos, size):
    W, H = img.size
    w = min(W, size * min(W, H))
    h = min(H, w * 1.3)
    # Feld um die Mitte des gewählten Rasterfelds legen und ganz im Bild halten
    x = min(max(0, pos[0] * W - w / 2), W - w)
    y = min(max(0, pos[1] * H - h / 2), H - h)
    return (x, y, w, h)


def anonymize(img: Image.Image, finder, mode: str, manual=None):
    """Gibt (Bild, Anzahl Bereiche) zurück. manual = (Position, Größe) ohne OpenCV."""
    img = img.convert("RGB").copy()
    if mode == "off":
        return img, 0
    if finder is not None:
        faces = finder.find(img)
        for x, y, w, h in faces:
            # Großzügiger Rand: Haaransatz, Kinn, Ohren
            px, py = w * 0.35, h * 0.5
            obscure(img, (x - px, y - py, w + 2 * px, h + py * 1.8), mode)
        return img, len(faces)
    if manual is not None:
        obscure(img, manual_box(img, *manual), mode)
        return img, 1
    return img, 0


# ---------------------------------------------------------------------------
# Bilder laden / speichern
# ---------------------------------------------------------------------------
def load_photo(path: str) -> Image.Image:
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = img.size
    s = min(1.0, (MAX_PIXELS / (w * h)) ** 0.5)
    nw, nh = max(16, round(w * s / 16) * 16), max(16, round(h * s / 16) * 16)
    return img.resize((nw, nh), Image.LANCZOS)


def strip_metadata(img: Image.Image) -> Image.Image:
    clean = Image.new("RGB", img.size)
    clean.paste(img.convert("RGB"))
    return clean


def output_dir() -> Path:
    for base in ("/sdcard/Pictures", "/storage/emulated/0/Pictures", str(Path.home() / "Pictures")):
        p = Path(base)
        if p.exists():
            out = p / "Faceless"
            out.mkdir(parents=True, exist_ok=True)
            return out
    out = Path.cwd() / "Faceless"
    out.mkdir(exist_ok=True)
    return out


def find_photo_hint():
    for d in ("/sdcard/DCIM/Camera", "/sdcard/Download", "/sdcard/Pictures"):
        p = Path(d)
        if p.exists():
            pics = sorted(
                [f for f in p.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")],
                key=lambda f: f.stat().st_mtime, reverse=True,
            )
            if pics:
                return pics[:5]
    return []


# ---------------------------------------------------------------------------
# Bild-Server (Gradio-HTTP-API, ohne gradio_client)
# ---------------------------------------------------------------------------
class ServerError(Exception):
    pass


def _request(url, data=None, headers=None, token=None, timeout=60):
    headers = dict(headers or {})
    headers["User-Agent"] = "faceless-editor/1.0"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        raise ServerError(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}")
    except urllib.error.URLError as e:
        raise ServerError(f"Keine Verbindung zum Bild-Server ({e.reason}).")


def upload(path, token=None):
    boundary = uuid.uuid4().hex
    with open(path, "rb") as f:
        payload = f.read()
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"files\"; filename=\"input.jpg\"\r\n"
        "Content-Type: image/jpeg\r\n\r\n"
    ).encode() + payload + f"\r\n--{boundary}--\r\n".encode()
    r = _request(f"{SPACE_URL}/upload", body,
                 {"Content-Type": f"multipart/form-data; boundary={boundary}"}, token)
    return json.load(r)[0]


def edit_on_server(image_path, prompt, steps=24, token=None):
    server_path = upload(image_path, token)
    data = [
        {"path": server_path, "meta": {"_type": "gradio.FileData"}},
        prompt, 0, True, 2.5, steps,
    ]
    r = _request(f"{SPACE_URL}/call/infer", json.dumps({"data": data}).encode(),
                 {"Content-Type": "application/json"}, token)
    event_id = json.load(r)["event_id"]

    # Ergebnis als Server-Sent-Events abholen
    stream = _request(f"{SPACE_URL}/call/infer/{event_id}", token=token, timeout=600)
    event = None
    for raw in stream:
        line = raw.decode("utf-8", "replace").strip()
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            payload = line[5:].strip()
            if event == "complete":
                result = json.loads(payload)[0]
                url = result.get("url") or f"{SPACE_URL}/file={result['path']}"
                fd, out = tempfile.mkstemp(suffix=".webp")
                os.close(fd)
                with _request(url, token=token, timeout=120) as img, open(out, "wb") as f:
                    f.write(img.read())
                return out
            if event == "error":
                try:
                    msg = json.loads(payload)
                except Exception:
                    msg = payload
                raise ServerError(str(msg) if msg not in (None, "null") else
                                  "Der Server hat die Anfrage abgelehnt (evtl. Kontingent oder Inhaltsprüfung).")
    raise ServerError("Keine Antwort vom Bild-Server.")


# ---------------------------------------------------------------------------
# Eingaben
# ---------------------------------------------------------------------------
def ask(text, default=""):
    v = input(f"{text}{f' [{default}]' if default else ''}: ").strip()
    return v or default


def choose(title, options, default=1):
    print(f"\n{title}")
    for i, (name, _) in enumerate(options, 1):
        print(f"  {i}) {name}")
    while True:
        v = ask("Nummer", str(default))
        if v.isdigit() and 1 <= int(v) <= len(options):
            return options[int(v) - 1]
        print("Bitte eine Nummer aus der Liste eingeben.")


def build_prompt(outfit, scene, style, extra):
    parts = []
    if outfit:
        parts.append(f"Change the person's clothing to: {outfit}.")
    if scene:
        parts.append(f"Replace the background and setting with: {scene}.")
    if style:
        parts.append(f"Render the whole image in this style: {style}.")
    if extra:
        parts.append(extra)
    if not parts:
        return None
    parts.append(
        "Keep the person's pose, body shape and proportions unchanged. "
        "Keep any pixelated or blurred area over the face exactly as it is. "
        "The person is a fully clothed adult."
    )
    return " ".join(parts)


def get_token():
    tok = os.environ.get("HF_TOKEN", "").strip()
    f = Path.home() / ".faceless_token"
    if not tok and f.exists():
        tok = f.read_text().strip()
    return tok if tok.startswith("hf_") else None


def explain(err: Exception) -> str:
    m = str(err)
    if re.search(r"quota|runs limit|exceeded", m, re.I):
        return ("Das kostenlose Tageskontingent ist aufgebraucht. Lege einen Hugging Face Token "
                "in ~/.faceless_token ab oder versuche es später erneut.")
    if re.search(r"moderat|flagged|not allowed|safety|nsfw", m, re.I):
        return "Der Server hat die Anfrage blockiert. " + BLOCK_MSG
    return f"Fehler: {m}"


# ---------------------------------------------------------------------------
# Hauptprogramm
# ---------------------------------------------------------------------------
def main():
    print("=" * 46)
    print("  🎭 Faceless Style Editor (Python)")
    print("=" * 46)

    path = sys.argv[1] if len(sys.argv) > 1 else ""
    if not path:
        hints = find_photo_hint()
        if hints:
            print("\nNeueste Fotos:")
            for i, h in enumerate(hints, 1):
                print(f"  {i}) {h}")
        path = ask("\nPfad zum Foto (oder Nummer von oben)")
        if path.isdigit() and hints and 1 <= int(path) <= len(hints):
            path = str(hints[int(path) - 1])
    if not Path(path).is_file():
        sys.exit(f"Datei nicht gefunden: {path}")

    outfit = ask("\nKleidung / Kostüm (z. B. silver elven armor)")
    scene = ask("Szene / Hintergrund (z. B. castle hall at night)")
    style_name, style = choose("Stil:", STYLES, default=3)
    extra = ask("Weitere Wünsche (optional)")
    face_name, mode = choose("Gesichtsschutz:", FACE_MODES, default=1)

    if BLOCKED_RE.search(" ".join([outfit, scene, extra])):
        sys.exit(BLOCK_MSG)
    prompt = build_prompt(outfit, scene, style, extra)
    if not prompt:
        sys.exit("Bitte Kleidung oder Szene beschreiben, oder einen Stil wählen.")

    print("\nBestätigung: Alle abgebildeten Personen sind volljährig, und ich bin die Person")
    print("auf dem Foto oder habe ihre Zustimmung.")
    if ask("Bestätigen? (ja/nein)", "nein").lower() not in ("ja", "j", "yes", "y"):
        sys.exit("Abgebrochen.")

    img = load_photo(path)
    finder, manual = None, None
    if mode != "off":
        if HAVE_CV2:
            finder = FaceFinder()
        else:
            print("\nOpenCV ist nicht installiert – bitte die Gesichtsposition selbst angeben.")
            _, pos = choose("Wo ist das Gesicht auf dem Foto?", POSITIONS, default=2)
            _, size = choose("Wie groß ist das Gesicht?", SIZES, default=2)
            manual = (pos, size)

    # Gesicht schon vor dem Senden unkenntlich machen (Datenschutz)
    send_img = img
    if mode != "off":
        print("Verpixle das Gesicht vor dem Senden…")
        send_img, n_before = anonymize(img, finder, "pixel", manual)
        if finder is not None:
            print(f"  {n_before} Gesicht(er) gefunden.")
    fd, tmp = tempfile.mkstemp(suffix=".jpg")
    os.close(fd)
    strip_metadata(send_img).save(tmp, "JPEG", quality=92)

    print("Bild wird an den Bild-Server gesendet und bearbeitet… (meist 20–60 Sekunden)")
    token = get_token()
    t = time.time()
    try:
        result = edit_on_server(tmp, prompt, steps=24, token=token)
    except Exception as e:
        sys.exit(explain(e))
    finally:
        os.remove(tmp)
    print(f"  fertig nach {time.time() - t:.0f} s")

    out_img = Image.open(result).convert("RGB")
    os.remove(result)
    out_img, n = anonymize(out_img, finder, mode, manual)
    out_img = strip_metadata(out_img)

    out = output_dir() / f"faceless_{time.strftime('%Y-%m-%d_%H-%M-%S')}.png"
    out_img.save(out, "PNG")

    print("\n✅ Gespeichert:", out)
    if mode == "off":
        print("Hinweis: Gesichtsschutz war ausgeschaltet.")
    elif n == 0:
        print("⚠️  Im Ergebnis wurde kein Gesicht erkannt – bitte das Bild selbst prüfen!")
    elif manual is not None:
        print("Der angegebene Bereich wurde unkenntlich gemacht, Metadaten entfernt.")
        print("⚠️  Bitte prüfe in der Galerie, ob das Gesicht vollständig verdeckt ist.")
    else:
        print(f"{n} Gesicht(er) unkenntlich gemacht, Metadaten entfernt.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nAbgebrochen.")
