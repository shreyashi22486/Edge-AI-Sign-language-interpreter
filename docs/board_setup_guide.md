# Board + LCD setup, step by step (NUCLEO-H753ZI + JHD162A with I2C backpack)

When you are done, the website sends each frame's hand keypoints to the STM32
over USB. The **STM32 runs both sign models**, decides the phrase, and writes it
on the **16×2 LCD**. The website then shows the board's answer, in English and Hindi.

```
 laptop                                         NUCLEO-H753ZI                         JHD162A LCD
 webcam → MediaPipe keypoints → features ──USB──► int8 → two-hand / one-hand model ─I2C─► "Thank you"
 website shows the board's answer  ◄────RES────── → decision → 6-of-8 vote          "thank you   97%"
```

Everything runs from the project folder. Open Terminal and run these first, in every new terminal:

```bash
cd ~/Desktop/College/OC/gesture_translator
source .venv/bin/activate
```

---

## 0. What you need

| Item | Notes |
|------|-------|
| NUCLEO-H753ZI | The board says **MB1364** and **ST-LINK V3** on it (order code `NUH753ZI$AT3`). |
| Micro-USB **data** cable | Some cables only charge and carry no data; those will not work. |
| JHD162A 16×2 LCD **with I2C backpack** | The small board on the LCD's back with a blue trimmer and 4 pins: `GND VCC SDA SCL`. |
| 4 **male-to-female** jumper wires | The backpack has pins (male) and the Nucleo's black sockets are holes (female), so female-to-female wires do **not** fit both ends. See step 3 if you only have female-to-female. |

You need **no** breadboard, resistor or soldering. The gold-ringed empty holes along both
long edges (CN11/CN12) are **not used**.

---

## 1. Check the jumpers (factory setting, nothing to change)

Your photo shows the factory setting. The one that matters is **JP2**, the power
selector at the top right, in the block labelled `STLINK / VIN / EXT / CHGR`. Its
jumper must sit on the **STLINK** row (the top one). Leave every other jumper as it is.

---

## 2. Flash the firmware first, without the LCD

Testing the board alone first means a later problem can only be the LCD wiring.

1. Plug the micro-USB cable into **CN1 "USB PWR"** at the **top** of the board (next
   to the ST-LINK chip). Do **not** use CN13 "User USB" at the bottom.
2. The **COM** LED near the USB connector and the green **5V PWR** LED light up. A drive
   called **`NOD_H753ZI`** appears in Finder.
3. Build and flash:

   ```bash
   gt-export-landmarks      # copies the website's two sign models into the firmware
   cd firmware
   make                     # prints the memory use; FLASH should be about 372 KB
   make flash               # copies the program onto the NOD_H753ZI drive
   cd ..
   ```

   During flashing the COM LED blinks and the drive disappears and comes back. Then the
   board restarts by itself.
   *Alternative:* drag `firmware/build/gesture_translator.bin` onto `NOD_H753ZI` in Finder.
   If a `FAIL.TXT` file appears on the drive, unplug, replug, and flash again.

4. **Sanity check.** Find the board's serial port and open a serial terminal:

   ```bash
   ls /dev/cu.usbmodem*                                       # e.g. /dev/cu.usbmodem1103
   python -m serial.tools.miniterm /dev/cu.usbmodem1103 921600
   ```

   Press the black **RESET** button **B2** (bottom right). You should see:

   ```
   BOOT,Gesture Translator firmware 2.0.0
   ERR,LCD,no I2C reply (check SDA->D14, SCL->D15, VCC->5V, GND)   <- expected: no LCD yet
   READY
   INFO,fw=2.0.0,board=NUCLEO-H753ZI,cpu_mhz=480,clock=HSE,...
   INFO,landmarks=1,lm_tag=ce47e596,lm_models=base,lm_arena_one=...,lm_smoothing=8/6/750,lcd=missing
   LABELS,none=,hello=Hello,yes=Yes,...,not_allowed=That's not allowed
   ```

   The green LED **LD1** blinks once a second, which means the firmware is running. Quit
   miniterm with **Ctrl + ]**. Only one program can use the port at a time.

   * `cpu_mhz=400` instead of 480 means an older revision of the chip. That's fine.
   * `clock=HSI` means the board uses its internal clock. That's fine too.
   * Nothing appears at all: wrong port name, or a charge-only cable.

---

## 3. Wire the LCD (4 wires)

> **Unplug the USB cable before wiring.** Check VCC and GND twice before plugging it back in.

All four wires go into the **black female sockets** (the Arduino-style "ZIO" headers). Hold
the board with the USB socket at the top and read the small labels printed next to the
sockets:

| Backpack pin | → Nucleo socket (printed label) | Header | STM32 pin |
|---|---|---|---|
| **GND** | **GND** (power socket, next to `5V`) | CN8 | — |
| **VCC** | **5V** (power socket: `IOREF RESET 3V3 5V GND GND VIN`) | CN8 | — |
| **SDA** | **D14** (also printed `SDA`) | CN7 | PB9 |
| **SCL** | **D15** (also printed `SCL`) | CN7 | PB8 |

```
   I2C backpack                Nucleo (black sockets)
   GND  ──────────────────────  GND   (power socket)
   VCC  ──────────────────────  5V    (power socket)   ← NOT 3V3
   SDA  ──────────────────────  D14 / SDA
   SCL  ──────────────────────  D15 / SCL
```

* D15 and D14 are the **last two sockets** of the digital header, after D13, GND and AREF
  (Arduino order: `D8 D9 D10 D11 D12 D13 GND AREF D14/SDA D15/SCL`).
* Swapping SDA and SCL does no damage; the LCD just stays blank and the board reports
  `ERR,LCD,no I2C reply`. Swap them and press **B1**.
* PB8/PB9 are 5 V-tolerant, so the backpack's pull-ups to 5 V are safe.
* **Only female-to-female wires?** Push a short piece of male pin header (or a male-to-male
  pin) into each of the 4 Nucleo sockets, then put your wire on it. Male-to-female wires
  are the cleaner fix.
* The backpack's **backlight jumper** (2 pins at its short end, labelled `LED`) must have
  its little cap on.

---

## 4. Power up: the board checks the LCD itself

Plug the USB cable back into CN1. Within half a second:

* the **backlight** comes on;
* the LCD shows

  ```
  Sanket  v2
  waiting for PC..
  ```

**No text, only backlight (or a row of boxes)?** Turn the **blue trimmer** on the backpack
slowly with a small screwdriver, from one end to the other, until the text appears. Almost
every new I2C LCD needs this once.

At start-up the firmware finds the backpack's I2C address (normally `0x27`, or `0x3F`),
writes test patterns into the LCD's memory and reads them back. In miniterm (press RESET
with it open) you see the result:

| Message | Meaning |
|---------|---------|
| `LCD,OK,i2c=0x27` | Everything works (the address may also be `0x3F`). |
| `ERR,LCD,no I2C reply (check SDA->D14, SCL->D15, VCC->5V, GND)` | Nothing answers: check the 4 wires, try swapping SDA/SCL. |
| `ERR,LCD,I2C board found but the LCD does not answer …` | The backpack answers but the LCD doesn't read back. Writing usually still works; check the LCD shows text. |
| `ERR,LCD,LCD data does not read back …,DB5(backpack P5)` | The backpack's pin layout is unusual. The display is still switched on; if the text is garbled, tell me the backpack's markings. |

After fixing a wire, press the **blue button B1**. It runs the check again, without
re-flashing or resetting.

What you see on the LCD:

| LCD shows | Cause | Fix |
|-----------|-------|-----|
| Backlight on, nothing at all | Contrast | Turn the blue trimmer |
| Backlight on, top row solid boxes | Contrast too high, or the LCD was never initialised | Turn the trimmer; check SDA/SCL, press B1 |
| No backlight | Backlight jumper missing, or no 5V | Put the jumper cap on; check VCC → 5V, GND → GND |
| Garbled characters | Loose SDA/SCL wire | Re-seat the wires, press B1 |

---

## 5. Run the website with the board

Close miniterm first. Then:

```bash
gt-web
```

The terminal prints `Board: connected on /dev/cu.usbmodem… (LCD ok)`. In the browser:

* The top bar shows **Board live · 480 MHz**, with a green pulsing dot.
* **Translate:** sign as before. Each phrase is now decided **on the STM32** and
  appears on the LCD at the same moment as on the website.
* **On the board:** the panels marked *Simulated* switch to **Live from board**:
  * the serial packet actually sent: 184 bytes for one hand, 532 for two;
  * the board's own `RES,…` replies;
  * the inference time measured on the Cortex-M7 (well under a millisecond);
  * the USB round-trip time.
* Unplug the board and the website carries on with the laptop alone. Plug it back
  in and it reconnects within 3 seconds; there's no need to restart `gt-web`.

The LCD:

```
Thank you              ← row 1: the last phrase (long ones scroll)
thank you     97%      ← row 2: what the board sees right now (or "no hand" / "no sign")
```

| Board | Meaning |
|-------|---------|
| LD1 green blinking (1 Hz) | running, heartbeat |
| LD1 green on for 0.4 s | a phrase was just committed |
| LD2 yellow flicker | a frame is being processed |
| LD3 red blinking fast | start-up error: the message is in miniterm |
| B1 (blue) | clears the phrase and re-checks the LCD |
| B2 (black) | reset |

Other options: `gt-web --board off` (laptop only) and `gt-web --board /dev/cu.usbmodem1103`
(pick a port).

---

## 6. After "Teach it your hands"

Training in the Teach tab changes the website's models, but not the board's. The dot on
the Board chip then turns orange, and the board panel says the models differ. Copy them over:

```bash
gt-export-landmarks
cd firmware && make && make flash && cd ..
```

Then restart `gt-web`.

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `Board: not connected (no ST-LINK serial port found)` | Cable in CN1 (top)? Is it a data cable? Is miniterm closed? |
| `the board runs old firmware without the hand-sign models` | Do step 2 (`make flash`). |
| Board chip orange: "different models" | Step 6. |
| `ERR,MODEL,…` at boot, LD3 blinking | Run `gt-export-landmarks`, then `make && make flash`. |
| Website works but the LCD stays on "waiting for PC.." | The board isn't receiving frames: is the board chip green? Is the camera on? |
| `FAIL.TXT` on the drive | Unplug, replug, flash again. |
| LCD problems | Step 4 tables (first: turn the blue trimmer), then press **B1** to re-check. |

---

## What runs where

| Step | Where |
|------|-------|
| Camera, MediaPipe hand keypoints, wrist-centred normalisation | laptop |
| int8 quantisation, two-hand model (87 inputs), one-hand model (42 inputs) | **STM32H753**, TFLite Micro + CMSIS-NN |
| Two-hand-or-one-hand decision, 6-of-8 vote, phrase table | **STM32H753** |
| 16×2 LCD | **STM32H753** (software I2C → PCF8574 backpack → HD44780, read-back self-test) |
| English + Hindi text, speech | laptop, shown from the board's answer |

The PC build of the same firmware code is tested against Python in
`tests/test_landmark_firmware.py`. On unseen HaGRID users it gives the same class
as Python, and its int8 accuracy is **99.1 %** for both one-hand and two-hand signs.

The older image pipeline still works as well: `gt-run` sends 160×120 camera frames,
and the STM32 crops them and runs the image CNN. See `docs/dataset_guide.md`.
