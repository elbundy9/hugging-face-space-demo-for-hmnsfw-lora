---
title: Faceless Style Editor
emoji: 🎭
colorFrom: purple
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
python_version: "3.12"
short_description: Kleidung, Szene & Stil ändern – Gesicht anonym
startup_duration_timeout: 1h
license: apache-2.0
---

# Faceless Style Editor

Foto hochladen, Kleidung/Kostüm, Szene und Stil beschreiben (Fantasy, Sci-Fi, Kino-Look, Videospiel …).
Danach wird das Gesicht automatisch verpixelt/weichgezeichnet und alle Metadaten (EXIF/GPS) entfernt.

- Bildbearbeitung: [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) + [4-Step Lightning LoRA](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning)
- Gesichtserkennung: [YuNet](https://huggingface.co/opencv/face_detection_yunet)
- Inhaltsfilter: [Falconsai/nsfw_image_detection](https://huggingface.co/Falconsai/nsfw_image_detection) – explizite Inhalte werden blockiert.
