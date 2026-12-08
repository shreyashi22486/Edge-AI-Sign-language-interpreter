# Gesture Translator

Real-time hand gesture → text translator for deaf and mute signers, running on an
**STM32 microcontroller** (NUCLEO-H753ZI, Cortex-M7 @ 480 MHz). It uses no cloud
and no laptop-side inference: the microcontroller crops, resizes, normalises,
runs an int8 CNN (TensorFlow Lite Micro + Arm CMSIS-NN), smooths the predictions
and decides which word to show.

The laptop only stands in for the hardware we don't have. Its webcam is the
camera sensor (it sends raw 160×120 frames over USB) and its window is the
display. See [docs/architecture.md](docs/architecture.md) for why the STM32H7
replaces the STM32N6 from the proposal.

```
webcam ──raw 160x120 frames──► STM32H753 ──"HELLO"──► display window (+ optional speech)
 (laptop)    USB / ST-LINK VCP   crop · resize · int8 CNN · vote   (laptop)
```

Vocabulary (24 phrases, English + हिंदी; 4 use both hands), configurable in
[config/gesture_config.json](config/gesture_config.json):

| # | Sign | English | हिंदी |
|---|------|---------|-------|
| 1 | Open palm, all five fingers spread | Hello | नमस्ते |
| 2 | Thumbs up | Yes | हाँ |
| 3 | Thumbs down | No | नहीं |
| 4 | Closed fist facing the camera | I need help | मुझे मदद चाहिए |
| 5 | OK sign: thumb and index make a circle | I am okay | मैं ठीक हूँ |
| 6 | Peace / V sign: index and middle finger | Thank you | धन्यवाद |
| 7 | Thumb and little finger out, like a phone | Please call me | कृपया मुझे फ़ोन करें |
| 8 | Only the index finger pointing up | Excuse me | सुनिए |
| 9 | Four fingers up, thumb folded in | Please wait | कृपया रुकिए |
| 10 | Rock sign: index and little finger up | That's great! | बहुत बढ़िया! |
| 11 | Only the little finger raised | I need the washroom | मुझे शौचालय जाना है |
| 12 | L shape: thumb out, index finger up | I don't understand | मुझे समझ नहीं आया |
| 13 | Flat palm, fingers held together | Stop! | रुको! |
| 14 | Three fingers up: index, middle, ring | I need water | मुझे पानी चाहिए |
| 15 | Thumb, index and middle finger up | I am hungry | मुझे भूख लगी है |
| 16 | Index and middle finger up, held together | Two minutes, please | दो मिनट दीजिए |
| 17 | Claw: all fingers bent like grabbing | Call a doctor | डॉक्टर को बुलाइए |
| 18 | Fingers curled as if holding a cup | Please give me that | कृपया वह मुझे दीजिए |
| 19 | Point your index finger at the camera | Your turn | आपकी बारी |
| 20 | Finger gun: thumb up, two fingers pointing sideways | Over there | वहाँ पर |
| 21 | Both hands: palms pressed together (namaste) | Welcome | आपका स्वागत है |
| 22 | Both hands: make a heart shape | Lots of love | ढेर सारा प्यार |
| 23 | Both hands: time-out T shape | I need a break | मुझे थोड़ा आराम चाहिए |
| 24 | Both arms crossed in an X | That's not allowed | यह मना है |

## Documents

| File | Contents |
|------|----------|
| [docs/Edge_AI_Project_Report.pdf](docs/Edge_AI_Project_Report.pdf) | **Full project report** (focus on the Edge AI part: model design for the MCU, int8 quantisation, TFLM + CMSIS-NN, memory map, on-device decisions, verification, results) |
| [docs/architecture.md](docs/architecture.md) | Architecture and design decisions |
| [docs/board_setup_guide.md](docs/board_setup_guide.md) | Board + LCD wiring, step by step |
| [docs/dataset_guide.md](docs/dataset_guide.md) | Collecting data, training and export |
| [docs/serial_protocol.md](docs/serial_protocol.md) | Laptop ⇄ board packet format |
| [docs/Project_Proposal.pdf](docs/Project_Proposal.pdf) | Original course proposal |
| [docs/Sanket_Presentation_Script.pdf](docs/Sanket_Presentation_Script.pdf) | Demo presentation script |

A ready-to-flash build of firmware 2.0.0 is in [firmware/prebuilt/](firmware/prebuilt/): copy
`gesture_translator.bin` onto the NUCLEO's ST-LINK USB drive.

## The website (laptop version, works today)

```bash
source .venv/bin/activate
gt-web                      # opens http://localhost:8000 (uses the STM32 board if it is plugged in)
```
* **Translate**: live camera with hand skeleton(s), a hold-to-confirm ring, the phrase in
  English + Hindi (+ transliteration), conversation log, read-aloud in English or Hindi,
  and the 24 signs with illustrations so anyone can try it.
* **On the board**: each frame as the STM32 processes it: hand keypoints, feature vector,
  int8 tensor, the exact serial packet, every neuron's activation, the output probabilities
  and the 6-of-8 vote. **With the NUCLEO board plugged in**, the board decides the phrase and
  the panels go *Live from board*: its own replies, inference time measured on the Cortex-M7,
  USB round trip, and the 16×2 LCD content. Without the board, the LEDs, LCD, serial output
  and timing are simulated, and each panel says which it is.
* **Teach it your hands**: record each sign for ~4 s, press *Train*. Both models fine-tune on
  your hands in ~20 s and are swapped in live. *Reset* returns to the original models.
* Light / night mode toggle (remembered between visits).

How it recognises signs: MediaPipe finds 21 keypoints per hand (laptop CPU), then two small
classifiers read the hand *shape*, ignoring background, lighting and position:

| Model | Input | Output | Trained on (HaGRIDv2) |
|-------|-------|--------|------------------------|
| one-hand | 42 numbers (one hand) | 20 signs + namaste + background | 787,984 hands |
| two-hand | 87 numbers (both hands + their geometry) | 4 two-hand signs + background | 166,704 hand pairs |

If two hands are visible and the two-hand model is confident (≥ 60 %), it decides;
otherwise the one-hand model reads the larger hand. Namaste is also learnt by the one-hand
model because the camera often sees pressed palms as a single hand.

| Test (people never seen in training) | Result |
|------|--------|
| One-hand model, 130,827 hands, single frame | **98.96 %** (signs only 99.27 %) |
| Two-hand model, 27,033 hand pairs, single frame | **99.68 %** |
| Full live pipeline on 556 real photos, all 24 signs (`gt-eval-photos`) | **97.84 %** single-shot |
| Website in Chrome, fake camera of real photos | every sign committed exactly once, ~20 fps |

Live, a phrase is only committed when 6 of the last 8 frames agree, which filters out single-frame
mistakes. Recording your own hands in *Teach* removes the remaining person-to-person differences.

Look-alike HaGRID gestures were left out on purpose: the "inverted" variants show the back of the
hand, which in 2-D keypoints is just a mirror image of the front, and "three3" ≈ "three".

## STM32 board + LCD

```bash
gt-export-landmarks                 # the website's two sign models -> firmware sources
cd firmware && make && make flash && cd ..
gt-web                              # finds the board: phrases are decided on the STM32 and shown on its LCD
```
The JHD162A 16×2 LCD has an I2C backpack and connects with 4 male-to-female wires:
GND → GND, VCC → 5V, SDA → D14, SCL → D15 (the Nucleo's black Arduino-style sockets).
At start-up the firmware finds the backpack, reads the LCD back and reports any problem. Step-by-step wiring and checks: **[docs/board_setup_guide.md](docs/board_setup_guide.md)**.

The older image pipeline still works as well: `gt-run` sends camera frames, and the STM32 runs an image CNN.
Collecting data, training and export: **[docs/dataset_guide.md](docs/dataset_guide.md)**.

## Project layout

```
gesture_translator/
├── config/gesture_config.json     gesture classes, words, image sizes (single source of truth)
├── firmware/                      STM32H753 firmware (C / C++, Makefile + arm-none-eabi-gcc)
│   ├── core/                      main, 480 MHz clocks, caches, LEDs/button, faults, HAL config
│   ├── drivers/                   USART3 ↔ ST-LINK virtual COM port (interrupt RX), HD44780 16×2 LCD
│   ├── app/                       main loop, packet protocol, LCD layout, image pre-processing, smoother
│   ├── ml/                        TFLite Micro: keypoint models + decision, image CNN, generated data
│   ├── linker/                    memory map (DTCM / AXI SRAM / flash)
│   └── third_party/               HAL, CMSIS, TFLM, CMSIS-NN (fetched, not committed)
├── python/
│   ├── gesture_common/            config, bit-exact port of the MCU pre-processing,
│   │                              smoother, serial protocol, int8 model runner
│   ├── gesture_web/               the website: FastAPI server + static/ (HTML, CSS, JS)
│   ├── gesture_host/              laptop app for the board: camera, board link, display (gt-run)
│   └── gesture_ml/                datasets, landmark + CNN training, export, evaluation
├── tests/                         pytest suite + PC build of the firmware logic (firmware_sim/)
├── docs/                          architecture, board guide, dataset guide, serial protocol
├── scripts/                       fetch_firmware_deps.sh, setup_python_env.sh
├── models/                        trained models: Keras, int8 .tflite, NumPy weights, test reports
└── data/                          datasets (git-ignored)
```

## Commands

| Command | What it does |
|---------|--------------|
| `gt-web` | **the website** (localhost:8000); `--board auto` (default) / `off` / a serial port |
| `gt-export-landmarks` | copy the website's current sign models (incl. personalised ones) into the firmware |
| `gt-import-hagrid-landmarks` / `gt-train-landmarks` | build the landmark dataset / train the sign model (`--personalize` = your recordings) |
| `gt-fetch-hagrid-samples` / `gt-eval-photos` | download real test photos / end-to-end accuracy on them |
| `gt-run` | live translator (`--backend local` = laptop simulation without the board, `--speak`, `--pixel-format rgb565`) |
| `gt-collect` | record your own gesture images (`--source board` = crop done on the STM32) |
| `gt-import-hagrid`, `gt-import-leap` | import public datasets |
| `gt-train` | train the CNN (group-aware train/val/test split) |
| `gt-export` | int8 quantisation → `.tflite` + firmware C sources (`--tflite` for Edge Impulse models) |
| `gt-evaluate` | accuracy + confusion matrix with the exact MCU arithmetic |
| `make` / `make flash` (in `firmware/`) | build / drag-and-drop flash |
| `pytest` | 64 tests: website end-to-end (also through a fake board running the firmware's classifier code), firmware keypoint models vs Python, LCD layout, firmware ⇄ Python bit-exactness, protocol, board link |

## Status

* Website + keypoint models: done and tested (see the table above).
* Board: firmware 2.0.0 runs both keypoint models on the STM32H753 (TFLite Micro + CMSIS-NN),
  decides, smooths and drives the 16×2 LCD. The website uses it automatically when it is plugged in.
  * The firmware's classifier code, compiled for the PC, gives the same class as Python. Its int8
    accuracy on unseen HaGRID users is **99.1 %** (one-hand and two-hand signs).
  * Not yet tested on the physical board: the I2C LCD driver and the measured inference time.
* The firmware builds without warnings: 372 KB flash, 84 KB DTCM, 459 KB AXI SRAM.
* The image CNN pipeline (`gt-run`) is unchanged; its model is an untrained placeholder until
  you run `gt-train` + `gt-export` (see the dataset guide).
