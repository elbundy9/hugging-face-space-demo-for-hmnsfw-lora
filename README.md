# Faceless Style Editor

Werkzeuge, um auf eigenen Fotos **Kleidung, Szene und Stil** zu ändern (Fantasy, Sci-Fi, Kino-Look,
Videospiel …) und das **Gesicht automatisch unkenntlich** zu machen – für Faceless-Content.
Alle Varianten entfernen außerdem die Metadaten (EXIF, GPS).

Explizite Inhalte werden nicht unterstützt: Ein Wortfilter blockiert sie, der Bild-Server
(FLUX.1 Kontext von Black Forest Labs) hat eine eigene Inhaltsprüfung, und die GPU-Variante prüft
Ein- und Ausgabe zusätzlich mit einem NSFW-Klassifikator. Vor jeder Bearbeitung muss bestätigt
werden, dass alle abgebildeten Personen volljährig sind und zugestimmt haben.

## Inhalt

| Ordner | Was | Status |
|---|---|---|
| [`space-static/`](space-static) | Web-App als Hugging Face **Static Space** (kostenlos). Gesichtserkennung (MediaPipe) im Browser, Bearbeitung über den öffentlichen Space `black-forest-labs/FLUX.1-Kontext-Dev`. | läuft als privater Space |
| [`android-app/`](android-app) | **Android-App** (WebView um die Web-App) mit Fotoauswahl und Speichern in die Galerie (`Bilder/Faceless`). | gebaut, auf Gerät ungetestet |
| [`python-termux/`](python-termux) | **Python-Skript** für Termux / Pydroid 3. OpenCV optional; ohne OpenCV wird die Gesichtsposition manuell gewählt. | läuft in Termux |
| [`space-gpu/`](space-gpu) | Eigener **Gradio-Space auf ZeroGPU** mit Qwen-Image-Edit-2511 + Lightning-LoRA, YuNet-Gesichtserkennung und NSFW-Filter. | noch nicht veröffentlicht (Konto braucht PRO oder 30 Tage Alter) |

## Hinweise

- Die automatische Gesichtserkennung findet nicht jedes Gesicht. Jedes Ergebnis vor dem
  Veröffentlichen prüfen.
- `space-static`, `android-app` und `python-termux` hängen vom öffentlichen FLUX.1-Kontext-Space ab.
  Ohne Hugging Face Token gibt es nur wenige Bearbeitungen pro Tag.

## Android-App bauen

```bash
export ANDROID_HOME=/pfad/zum/android-sdk   # mit platforms;android-35 und build-tools;35.0.0
export KEYSTORE=/pfad/zu/deinem.keystore KS_PASS='…'
android-app/build.sh
```

Keystore und APK gehören nicht ins Repository (siehe `.gitignore`).

## Python-Skript (Termux)

```bash
pkg install python python-pillow
termux-setup-storage
python faceless_editor.py
```
