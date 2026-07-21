AGRISCAN LITE - Android app (on-device, offline)
================================================

This is your plant-disease model turned into a mobile app. The model runs
ON THE PHONE - no server, no login, no internet, no MongoDB.

BUILD STEPS
-----------
1. Put this AgriScanLite folder and convert_to_tflite.py next to your
   trained project (the folder that has models/ and class_names.txt).

2. Convert your model:
       python convert_to_tflite.py
   This creates model.tflite/labels.txt/preprocess.txt and copies them into
   AgriScanLite/app/src/main/assets/. Delete PUT_MODEL_HERE.txt after.

3. Install Android Studio (free). File > Open > select the AgriScanLite folder.
   Wait for Gradle to sync (first time downloads dependencies - needs internet).

4. Plug in an Android phone (USB debugging on) or start an emulator,
   press the green Run button. The app installs and opens.

5. To share the app as a file: Build > Build APK(s). The .apk appears in
   app/build/outputs/apk/debug/ - send that file to any Android phone.

NOTES
-----
- The treatment matching bug from your web app is already fixed here.
- A 40% confidence threshold is built in (low-confidence images show a warning).
- minSdk 24 = Android 7.0 and up.
