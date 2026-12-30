#!/usr/bin/env bash
# Baut FacelessEditor.apk ohne Gradle (nur Android-SDK-Werkzeuge).
#
# Voraussetzungen:
#   ANDROID_HOME   Pfad zum Android-SDK mit "platforms;android-35" und "build-tools;35.0.0"
#   KEYSTORE       Pfad zu deinem Signier-Keystore (NICHT ins Repo legen)
#   KS_PASS        Passwort des Keystores
#   KS_ALIAS       Alias des Schlüssels (Standard: faceless)
#
# Neuen Keystore anlegen (einmalig, gut aufbewahren – Updates brauchen denselben Schlüssel):
#   keytool -genkeypair -keystore my.keystore -alias faceless -keyalg RSA -keysize 2048 -validity 10000
set -euo pipefail
cd "$(dirname "$0")"
: "${ANDROID_HOME:?ANDROID_HOME setzen}"; : "${KEYSTORE:?KEYSTORE setzen}"; : "${KS_PASS:?KS_PASS setzen}"
KS_ALIAS="${KS_ALIAS:-faceless}"
BT="$ANDROID_HOME/build-tools/35.0.0"; JAR="$ANDROID_HOME/platforms/android-35/android.jar"
B=build; rm -rf "$B"; mkdir -p "$B/res" "$B/classes" "$B/dex"

"$BT/aapt2" compile --dir res -o "$B/res/"
"$BT/aapt2" link -o "$B/base.apk" -I "$JAR" --manifest AndroidManifest.xml -A assets "$B"/res/*.flat \
  --java "$B/gen" --min-sdk-version 29 --target-sdk-version 35 --version-code 1 --version-name 1.0
javac -nowarn --release 11 -cp "$JAR" -d "$B/classes" "$B/gen/de/faceless/editor/R.java" src/de/faceless/editor/MainActivity.java
"$BT/d8" --release --min-api 29 --lib "$JAR" --output "$B/dex" $(find "$B/classes" -name '*.class')
cp "$B/base.apk" "$B/unsigned.apk"; (cd "$B/dex" && zip -q ../unsigned.apk classes.dex)
"$BT/zipalign" -f -p 4 "$B/unsigned.apk" "$B/aligned.apk"
"$BT/apksigner" sign --ks "$KEYSTORE" --ks-key-alias "$KS_ALIAS" --ks-pass env:KS_PASS \
  --out FacelessEditor.apk "$B/aligned.apk"
"$BT/apksigner" verify FacelessEditor.apk && echo "Fertig: $(pwd)/FacelessEditor.apk"
