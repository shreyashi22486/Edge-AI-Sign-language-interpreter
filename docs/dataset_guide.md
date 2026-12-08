# Dataset, training and export

All images end up in `data/processed/<class_id>/` as 96×96 grayscale PNGs. The
classes and their words are defined in `config/gesture_config.json`:

| class id    | word       | gesture                         | HaGRID class |
|-------------|------------|---------------------------------|--------------|
| `none`      | (nothing)  | empty box / hand doing nothing  | `no_gesture` + background crops |
| `hello`     | HELLO      | open palm, fingers spread       | `palm`       |
| `yes`       | YES        | thumbs up                       | `like`       |
| `no`        | NO         | thumbs down                     | `dislike`    |
| `help`      | HELP       | closed fist                     | `fist`       |
| `okay`      | OKAY       | OK sign                         | `ok`         |
| `thank_you` | THANK YOU  | peace / V sign                  | `peace`      |

To change the vocabulary, edit the JSON (exactly one class must have an empty word: the
background class), then re-import or
re-collect, retrain, and run `gt-export` (it regenerates `gesture_labels.h`).

## 1. Your own images (most important)

```bash
gt-collect                      # crop done by the Python port (bit-identical to the MCU)
gt-collect --source board       # crop done on the STM32 itself, image sent back and saved
```
Number keys pick the class, SPACE starts/stops recording (4 images/s), Q quits.
Aim for **150–300 images per class over 4–6 short sessions** (vary distance,
angle, left/right hand, background, lighting, both team members). Record
`none` as well: empty box, face, a relaxed hand, and moving into/out of the box.

## 2. HaGRID (public, large)

Download either the full HaGRID, HaGRIDv2, or the Kaggle subset
**"hagrid-sample-30k-384p"** (≈ 1.3 GB, enough here). Then:

```bash
gt-import-hagrid --images-dir ~/datasets/hagrid-sample-30k-384p \
                 --annotations-dir ~/datasets/hagrid-sample-30k-384p/ann_train_val \
                 --max-per-class 1500
```
The importer crops each hand with a random margin, converts it to gray, and adds
no-hand background crops to `none`. Files are named by HaGRID `user_id`, so one
person never appears in both training and test.

## 3. LeapGestRecog (optional)

Near-infrared images (different look). Only `hello`, `help` and `okay` are mapped:
```bash
gt-import-leap --dataset-dir ~/datasets/leapGestRecog --max-per-class 600
```

*Sign Language MNIST* contains ASL **letters**, not our word gestures, so it is
not imported.

## 4. Train → export → evaluate

```bash
gt-train                 # → models/gesture_cnn.keras, models/dataset_split.json
gt-export                # → int8 .tflite + firmware/ml/src/gesture_model_data.cc + gesture_labels.h
gt-evaluate              # confusion matrix on the held-out test split (exact MCU arithmetic)
gt-run --backend local   # try it live on the laptop before flashing
```
Splits are group-aware: whole recording sessions, HaGRID users and Leap
subjects stay in one split, so the test accuracy is honest.

## Alternative: Edge Impulse (as in the proposal)

1. Upload `data/processed/` to an Edge Impulse project (`edge-impulse-uploader
   --category split --label <class_id> data/processed/<class_id>/*.png`, one class at a time).
2. Impulse: image 96×96, **grayscale**, Transfer learning (MobileNetV2 0.35) or Classification.
3. Dashboard → Download → **TensorFlow Lite (int8 quantized)** model.
4. `gt-export --tflite ~/Downloads/ei-…-int8.tflite` then rebuild and flash the firmware.

The class order in Edge Impulse is alphabetical. **Reorder `classes` in
`gesture_config.json` to match** before exporting (the exporter checks the count,
not the names). If `AllocateTensors` fails on the board (bigger model), raise
`APP_TENSOR_ARENA_BYTES` in `firmware/app/inc/app_config.h` (AXI SRAM has room to ~430 KB).
