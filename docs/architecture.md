# Architecture and design decisions

## Hardware substitution (proposal → what we have)

| Proposal          | Used here                                  | Why |
|-------------------|--------------------------------------------|-----|
| STM32N6 (NPU)     | **NUCLEO-H753ZI**: STM32H753ZI, Cortex-M7 @ 480 MHz, 2 MB flash, 1 MB RAM | Most compute and RAM of the two boards available. The int8 CNN runs on the CPU with Arm **CMSIS-NN** SIMD kernels instead of an NPU. |
| (spare)           | NUCLEO-C5A3ZG (STM32C5, Cortex-M33)        | Not used: far less RAM and speed for a 96×96 CNN. |
| Camera module     | Laptop webcam, acting as a camera sensor   | No camera module available. The laptop only crops the webcam image to 4:3 and downsizes it to 160×120 (QQVGA, the native size of cheap DCMI sensors like the OV7670) before sending the raw pixels to the board. |
| OLED/LCD display  | **JHD162A 16×2 character LCD** (HD44780) on the board, plus the website | The STM32 drives the LCD itself (4-bit bus, busy-flag reads, wiring self-test). The website shows the board's answer in English and Hindi. |

There are two pipelines. Both leave the classification and the translation to the microcontroller.

* **Hand-keypoint pipeline (the website, `gt-web`, firmware 2.x).** The laptop finds 21
  hand keypoints per hand (MediaPipe) and normalises them. The STM32 then does the
  rest: **int8 quantisation, the two-hand and one-hand MLPs, the decision between
  them, temporal smoothing, choosing the phrase, and showing it on the LCD**.
  This is the 99 % pipeline.
* **Image pipeline (`gt-run`).** The laptop acts as a camera sensor (160×120 frames).
  The STM32 does the **hand-region crop, grayscale conversion, resize, int8
  normalisation, CNN inference, smoothing and the word**.

## Data flow: hand-keypoint pipeline (website + board)

```
 laptop (gt-web)                              USB (ST-LINK VCP, 921600 Bd)      NUCLEO-H753ZI
 ──────────────────────────────               ─────────────────────────────     ─────────────────────────────────────
 webcam → MediaPipe: 21 keypoints/hand
   └─ wrist-centred, scaled features ──GTFR 0x05 / 0x06 (184 / 532 B)──►  ring buffer (USART3 interrupt)
      (42 one hand, + 87 two hands)                                       └─ landmark_classifier_decide():
                                                                             float → int8, two-hand MLP if two
                                                                             hands (≥ 60 % → sign), else one-hand
                                                                             MLP (TFLM + CMSIS-NN)
                                                                          └─ gesture_smoother: 6 of 8 frames
 website: English + Hindi, speech  ◄──────── "RES,…,Thank you" ────────   └─ lcd_view → lcd_hd44780: 16×2 LCD
   ("Board live", measured µs)                                            └─ LEDs, button B1 (clear + LCD check)
```

## Data flow: image pipeline (gt-run)

```
 laptop                                   USB (ST-LINK VCP, 921600 Bd)       NUCLEO-H753ZI
 ───────────────────────────────          ─────────────────────────────      ─────────────────────────────────────────
 webcam 1280x720 BGR
   └─ crop 4:3, resize 160x120,  ──GTFR packet (19.2 KB + CRC16)──►  receive_packet()  (AXI SRAM frame buffer)
      grayscale ("sensor")                                            └─ image_crop_resize_gray(): centred 120x120
                                                                         ROI, fixed-point bilinear → 96x96 uint8
                                                                      └─ image_quantize_int8(): LUT → int8 tensor
                                                                      └─ gesture_classifier_run(): TFLM + CMSIS-NN
                                                                      └─ gesture_smoother_update(): 3-of-5 vote,
                                                                         commit word once per gesture
 display window  ◄────────────── "RES,…,HELLO" ─────────────────────  └─ LEDs: yellow = busy, green = word
   sentence, confidence, MCU timings, (speech)                           blue button B1 → "EVT,BUTTON" (clear)
```

## Firmware layout (`firmware/`)

| Folder     | Contents |
|------------|----------|
| `core/`    | `main.c`, 480 MHz clock tree + caches + DWT cycle counter (`system_clock.c`), LEDs/button (`board_io.c`), fault handlers, newlib syscalls, HAL config, board pin map |
| `drivers/` | `vcp_uart.c`: USART3, interrupt-driven receive into a 4 KB ring buffer (no DMA → no cache-coherency issues), blocking transmit. `lcd_hd44780.c`: 16×2 LCD on a 4-bit bus with R/W, busy-flag polling and a read-back wiring self-test |
| `app/`     | `gesture_app.c` (main state machine), `frame_protocol.c`, `image_preprocessing.c`, `gesture_smoother.c`, `lcd_view.c` (what the LCD shows). All but the first have **no HAL dependency** and are unit-tested on the PC. |
| `ml/`      | `landmark_classifier.cc` (the two keypoint MLPs + the decision), `gesture_classifier.cc` (image CNN), both over TensorFlow Lite Micro; generated `landmark_model_data.*` (gt-export-landmarks), `gesture_model_data.cc` (gt-export), `gesture_labels.h` |
| `linker/`  | memory map: code + model in flash, stack/globals in DTCM, tensor arena + frame buffer in AXI SRAM |

Memory (firmware 2.0.0, from `make`):

| Region      | Used     | Of      |
|-------------|----------|---------|
| Flash       | 362 KB (incl. the two keypoint models 67.5 + 77.3 KB and the image CNN) | 2 MB |
| DTCM        | 84 KB (two 16 KB keypoint-model arenas, ~5.7 KB used each, + stack) | 128 KB |
| AXI SRAM    | 459 KB (384 KB image-CNN arena, 75 KB frame buffer) | 512 KB |

## The model

`python/gesture_ml/model_architecture.py`: Conv(16, stride 2) → 4 × depthwise-separable
blocks (32, 64, 128, 128) with max-pooling → global average pool → dropout → dense
softmax. Input is 96×96×1 int8 and output is 7 classes. It has about 40 k parameters,
which is ~52 KB as an int8 flatbuffer and ~5 M multiply-accumulates per frame.
That matches the proposal's Conv → Pool → FC → Softmax design in a form small
enough for a Cortex-M7.

## Correctness guarantees (tests/)

* `test_firmware_parity.py` compiles the firmware's C files on the PC and checks
  that they are **bit-identical** to the Python tools for CRC, ROI, bilinear
  resize (GRAY8 and RGB565), int8 lookup table and smoother. It also runs the
  firmware's **actual `gesture_classifier.cc` + TFLM** and checks that every
  (class, confidence) equals the Python int8 evaluation. So the accuracy
  reported by `gt-evaluate` is the accuracy the board will have.
* `test_landmark_firmware.py` runs the firmware's **actual `landmark_classifier.cc` + TFLM**
  on HaGRID test users. It checks that the class equals the Python int8 reference (the
  only difference is TFLM's fixed-point softmax, at most 40 ‰ in confidence) and
  that the board's int8 accuracy is ≥ 97 % (it measures 99.1 %).
* `test_lcd_view.py`: what the LCD shows (scrolling, live row, link timeout), from the C code.
* `test_serial_protocol.py`: packets built by Python are accepted by the C validator.
* `test_board_link.py` and `test_web_server.py`: the laptop client and the whole website
  run against a fake board on a pseudo-terminal (`tests/fake_board.py`). It answers with
  the firmware's own classifier code, so the website → board → LCD path is tested
  without hardware.

## Why the gesture → word table lives on the MCU

`gesture_labels.h` is generated from `config/gesture_config.json` and compiled
into the firmware. The board sends the final word (e.g. `THANK YOU`). The
laptop displays it without interpreting anything, so the translator logic stays
on the MCU, as the proposal requires.
