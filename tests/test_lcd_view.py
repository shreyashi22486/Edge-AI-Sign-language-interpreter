"""What the 16x2 LCD shows: firmware/app/src/lcd_view.c, compiled for the PC."""
from __future__ import annotations

import ctypes

import pytest


class LcdView(ctypes.Structure):
    _fields_ = [("phrase", ctypes.c_char * 48), ("phrase_since_ms", ctypes.c_uint32),
                ("live", ctypes.c_char * 17), ("last_frame_ms", ctypes.c_uint32), ("any_frame", ctypes.c_bool)]


@pytest.fixture
def lcd(firmware_logic):
    lib = firmware_logic
    lib.lcd_view_set_phrase.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
    lib.lcd_view_set_live.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint16,
                                      ctypes.c_uint32]
    lib.lcd_view_render.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_char_p]
    view = LcdView()
    lib.lcd_view_init(ctypes.byref(view))

    class Lcd:
        def phrase(self, text: str, now: int) -> None:
            lib.lcd_view_set_phrase(ctypes.byref(view), text.encode(), now)

        def live(self, class_id: str | None, permille: int, now: int) -> None:
            lib.lcd_view_set_live(ctypes.byref(view), class_id.encode() if class_id else None, b"none",
                                  permille, now)

        def clear(self) -> None:
            lib.lcd_view_clear(ctypes.byref(view))

        def rows(self, now: int) -> tuple[str, str]:
            r0, r1 = ctypes.create_string_buffer(17), ctypes.create_string_buffer(17)
            lib.lcd_view_render(ctypes.byref(view), now, r0, r1)
            return r0.value.decode(), r1.value.decode()
    return Lcd()


def test_boot_screen_until_the_laptop_sends(lcd):
    assert lcd.rows(0) == ("Sanket  v2      ", "waiting for PC..")
    lcd.live(None, 1000, 100)
    assert lcd.rows(150) == ("Show a sign...  ", "no hand         ")


def test_live_row(lcd):
    lcd.live("thank_you", 968, 10)
    assert lcd.rows(20)[1] == "thank you    97%"
    lcd.live("dont_understand", 1000, 30)
    assert lcd.rows(40)[1] == "dont unders 100%"          # 11 characters of the id + percentage
    lcd.live("none", 990, 50)
    assert lcd.rows(60)[1] == "no sign         "
    assert lcd.rows(60 + 3001)[1] == "waiting for PC.."      # laptop stopped sending


def test_short_phrase_stays_and_long_phrase_scrolls(lcd):
    lcd.live("yes", 900, 0)
    lcd.phrase("Thank you", 0)
    assert lcd.rows(5000)[0] == "Thank you       "
    lcd.phrase("Please give me that", 1000)                 # 19 characters > 16
    assert lcd.rows(1000)[0] == "Please give me t"
    assert lcd.rows(1000 + 1499)[0] == "Please give me t"       # pause at the start
    assert lcd.rows(1000 + 1500 + 300)[0] == "lease give me th"    # then one step per 300 ms
    loop = 19 + 4
    assert lcd.rows(1000 + 1500 + 300 * loop)[0] == "Please give me t"  # wraps around
    assert lcd.rows(1000 + 1500 + 300 * 17)[0] == "at    Please giv"


def test_non_ascii_is_replaced_and_clear(lcd):
    lcd.live("yes", 900, 0)
    lcd.phrase("Café", 0)
    assert lcd.rows(10)[0].startswith("Caf??")             # UTF-8 bytes are not in the LCD's ROM
    lcd.clear()
    assert lcd.rows(20)[0] == "Show a sign...  "
