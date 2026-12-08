# Serial protocol (laptop ⇄ STM32)

Transport: the ST-LINK V3 **Virtual COM Port** (USART3 on PD8/PD9 of the
NUCLEO-H753ZI, shows up as `/dev/cu.usbmodem…` on macOS). Default
**921600 baud**, 8N1, no flow control. Strict request/response: the laptop sends
one packet and waits for the answer before sending the next.

## Laptop → MCU: binary packet (little-endian)

| offset | size | field          | notes                                               |
|-------:|-----:|----------------|-----------------------------------------------------|
| 0      | 4    | magic          | ASCII `GTFR`, used to (re)synchronise               |
| 4      | 1    | `msg_type`     | see below                                           |
| 5      | 1    | `pixel_format` | 0 = GRAY8 (1 B/px), 1 = RGB565 LE (2 B/px), 3 = FLOAT32 features (4 B each) |
| 6      | 2    | `width`        | pixels, or number of features; 0 for commands       |
| 8      | 2    | `height`       | pixels, or 1 for features; 0 for commands           |
| 10     | 4    | `payload_len`  | must equal `width*height*bytes_per_pixel`           |
| 14     | N    | payload        | raw pixels (row-major) or float32 features          |
| 14+N   | 2    | CRC-16         | CCITT-FALSE (poly 0x1021, init 0xFFFF) over bytes 4…14+N |

| `msg_type` | name               | reply                                   |
|-----------:|--------------------|-----------------------------------------|
| 0x01       | CLASSIFY_FRAME     | `RES,…`                                 |
| 0x02       | PREPROCESS_FRAME   | `IMG,w,h,n` + n raw bytes (MCU's 96×96 crop) |
| 0x03       | GET_INFO           | `INFO,…` then `LABELS,…`                |
| 0x04       | RESET_SMOOTHER     | `OK,RESET`                              |
| 0x05       | CLASSIFY_LANDMARKS | `RES,…`: one hand, 42 float32 features (`width` 0 = no hand in view) |
| 0x06       | CLASSIFY_TWO_HANDS | `RES,…`: two hands, 42 one-hand features of the larger hand + 87 two-hand features |

Max frame: 320×240 GRAY8 / 160×240 RGB565 (76 800 bytes).

### Hand-keypoint frames (firmware 2.x, used by the website)

The laptop sends the normalised keypoint features (`gesture_common/landmark_features.py`)
as little-endian float32. The **board** quantises them to int8 with its own models'
parameters, runs the two-hand model (0x06 only) and the one-hand model, decides,
smooths (6 of 8 frames, ≥ 75 %) and updates the LCD. The 6th field of its `RES`
line is the model it used: 0 none, 1 one-hand, 2 two-hand.

| Frame | Bytes on the wire |
|-------|------------------:|
| no hand (0x05, width 0) | 16 |
| one hand (0x05, 42 features) | 184 |
| two hands (0x06, 42 + 87 features) | 532 |

At 921600 baud a two-hand frame plus its reply takes about 6 ms on the wire, versus
about 210 ms for a 160×120 image frame. The firmware receives through a 4 KB
interrupt-driven ring buffer, so it can update the LCD while the next packet arrives.

## MCU → laptop: text lines (`\n` terminated)

```
BOOT,Gesture Translator firmware 2.0.0
LCD,OK                    (or ERR,LCD,<reason>[,<wire>...]: the LCD wiring self-test, at boot and on B1)
READY
INFO,fw=2.0.0,board=NUCLEO-H753ZI,cpu_mhz=480,clock=HSE,input=96x96,classes=25,arena_used=…,model=…
INFO,landmarks=1,lm_tag=ce47e596,lm_models=base,lm_arena_one=…,lm_arena_two=…,lm_smoothing=8/6/750,lcd=ok
LABELS,none=,hello=Hello,yes=Yes,…,two_minutes=Two minutes, please,…
RES,<seq>,<top_class>,<confidence_permille>,<stable_class>,<committed_class>,<preprocess_us | model>,<inference_us>,<committed_phrase>
IMG,96,96,9216            (followed by 9216 raw bytes)
EVT,BUTTON                (blue user button pressed: smoother reset, LCD re-checked, laptop clears the text)
ERR,<CODE>,<detail>       (LINK, HEADER, CRC, PREPROCESS, INFERENCE, MODEL, LCD)
```

`stable_class` / `committed_class` are `-1` when undecided / no new word. The
phrase is the **last** field and may contain spaces and commas. It is filled only
on the frame where the MCU commits a new phrase. In `LABELS`, a piece without
`=` belongs to the previous phrase ("Two minutes, please"). `lm_tag` is the CRC-32
of the two int8 models; the website compares it with its own models.

## Timing at 921600 baud (160×120 GRAY8 frame)

19 216 bytes × 10 bits ÷ 921 600 ≈ **210 ms transfer**, plus pre-processing and
inference on the MCU (the app shows the measured times). That gives roughly 4 frames/s.
To go faster, build with `make BAUD=2000000` and run `gt-run --baud 2000000`
(the ST-LINK V3 supports it). The two values must match.
