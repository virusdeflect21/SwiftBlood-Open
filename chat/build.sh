#!/bin/bash
# Rebuild SwiftBlood Chat CLI (zipapp + Linux ELF + Windows exe) + APK.
set -euo pipefail
cd "$(dirname "$0")"
rm -rf cli/stage && mkdir -p cli/stage dist
cp -r ~/workspace/swiftblood-python-push/python/src/swiftblood cli/stage/
find cli/stage -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true
cp cli/app.py cli/stage/__main__.py
cp cli/channel_engine.py cli/stage/channel_engine.py
cp cli/chat.blood cli/stage/swiftblood/blood/chat.blood 2>/dev/null || true
python3 -m zipapp cli/stage -p "/usr/bin/env python3" -o dist/swiftblood-chat
chmod +x dist/swiftblood-chat
python3 - <<'PY'
data=open('dist/swiftblood-chat','rb').read()
open('cli/payload.h','w').write(
 'static const unsigned char payload[]={'+','.join(map(str,data))+
 '};\nstatic const unsigned int payload_len=%d;\n'%len(data))
PY
gcc -O2 -o dist/swiftblood-chat-linux cli/launcher.c
command -v x86_64-w64-mingw32-gcc >/dev/null && \
  x86_64-w64-mingw32-gcc -O2 -o dist/swiftblood-chat.exe cli/launcher.c || \
  echo "mingw missing: skipped .exe"
# APK (needs ANDROID_HOME with build-tools + platforms;android-34, JDK)
if [ -n "${ANDROID_HOME:-}" ]; then
  BT=$(ls -d "$ANDROID_HOME"/build-tools/* | sort -V | tail -1)
  AJ="$ANDROID_HOME/platforms/android-34/android.jar"
  rm -rf android/build && mkdir -p android/build/classes android/build/dex
  javac -parameters --release 8 -cp "$AJ" -d android/build/classes \
    $(find android/src -name '*.java')
  "$BT/d8" --min-api 26 --lib "$AJ" --output android/build/dex \
    $(find android/build/classes -name '*.class')
  "$BT/aapt2" link -o android/build/unsigned.apk -I "$AJ" \
    --manifest android/AndroidManifest.xml -A android/assets \
    --min-sdk-version 26 --target-sdk-version 34
  cd android/build && zip -q unsigned.apk -j dex/classes.dex && cd ../..
  "$BT/zipalign" -f 4 android/build/unsigned.apk android/build/aligned.apk
  [ -f android/debug.keystore ] || keytool -genkeypair -keystore android/debug.keystore \
    -storepass android -keypass android -alias androiddebugkey \
    -dname "CN=SwiftBlood Debug" -keyalg RSA -keysize 2048 -validity 10000
  "$BT/apksigner" sign --ks android/debug.keystore --ks-pass pass:android \
    --out dist/swiftblood-chat.apk android/build/aligned.apk
  "$BT/apksigner" verify dist/swiftblood-chat.apk
fi
ls -lh dist/
