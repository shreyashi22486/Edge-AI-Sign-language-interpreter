/**
 * @file    main.c
 * @brief   Gesture Translator firmware entry point (NUCLEO-H753ZI, STM32H753ZI @ 480 MHz).
 */
#include "app_config.h"
#include "board_io.h"
#include "gesture_app.h"
#include "stm32h7xx_hal.h"
#include "system_clock.h"
#include "vcp_uart.h"

static void fatal_error_blink(void)
{
    board_led_set(BOARD_LED_GREEN, false);
    board_led_set(BOARD_LED_YELLOW, false);
    for (;;)
    {
        board_led_toggle(BOARD_LED_RED);
        HAL_Delay(150);
    }
}

int main(void)
{
    system_cpu_cache_enable();
    HAL_Init();

    system_clock_source_t clock_source;
    const bool clock_ok = system_clock_config(&clock_source);

    board_io_init();
    system_cycle_counter_init();

    if (!clock_ok || !vcp_uart_init(APP_VCP_BAUD_RATE))
    {
        fatal_error_blink();
    }

    vcp_uart_write_string("\nBOOT,Gesture Translator firmware " APP_FIRMWARE_VERSION "\n");

    const char *clock_name = (clock_source == SYSTEM_CLOCK_SOURCE_HSE) ? "HSE" : "HSI";
    if (!gesture_app_init(clock_name))
    {
        fatal_error_blink();
    }

    for (;;)
    {
        gesture_app_poll();
    }
}
