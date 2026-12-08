/**
 * @file    board_io.h
 * @brief   User LEDs and the user button of the Nucleo board.
 *
 * LED meaning in the Gesture Translator:
 *   green  : heartbeat while idle, stays on briefly when a word is committed
 *   yellow : on while a frame is being pre-processed + classified
 *   red    : fatal error (model failed to load, clock failure, hard fault)
 */
#ifndef BOARD_IO_H
#define BOARD_IO_H

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum
{
    BOARD_LED_GREEN = 0,
    BOARD_LED_YELLOW,
    BOARD_LED_RED,
    BOARD_LED_COUNT
} board_led_t;

void board_io_init(void);

void board_led_set(board_led_t led, bool on);
void board_led_toggle(board_led_t led);

/** Returns true exactly once per (debounced) press of the user button B1. */
bool board_button_was_pressed(void);

#ifdef __cplusplus
}
#endif

#endif /* BOARD_IO_H */
