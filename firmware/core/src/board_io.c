/**
 * @file    board_io.c
 * @brief   User LEDs and debounced user-button handling.
 */
#include "board_io.h"

#include "board_config.h"

#define BUTTON_DEBOUNCE_MS  50U

typedef struct
{
    GPIO_TypeDef *port;
    uint16_t      pin;
} led_pin_t;

static const led_pin_t s_led_pins[BOARD_LED_COUNT] = {
    [BOARD_LED_GREEN]  = { BOARD_LED_GREEN_PORT,  BOARD_LED_GREEN_PIN  },
    [BOARD_LED_YELLOW] = { BOARD_LED_YELLOW_PORT, BOARD_LED_YELLOW_PIN },
    [BOARD_LED_RED]    = { BOARD_LED_RED_PORT,    BOARD_LED_RED_PIN    },
};

static bool     s_button_last_state;
static uint32_t s_button_last_change_ms;

void board_io_init(void)
{
    __HAL_RCC_GPIOB_CLK_ENABLE();
    __HAL_RCC_GPIOC_CLK_ENABLE();
    __HAL_RCC_GPIOE_CLK_ENABLE();

    GPIO_InitTypeDef gpio = {0};
    gpio.Mode  = GPIO_MODE_OUTPUT_PP;
    gpio.Pull  = GPIO_NOPULL;
    gpio.Speed = GPIO_SPEED_FREQ_LOW;

    for (int i = 0; i < BOARD_LED_COUNT; ++i)
    {
        HAL_GPIO_WritePin(s_led_pins[i].port, s_led_pins[i].pin, GPIO_PIN_RESET);
        gpio.Pin = s_led_pins[i].pin;
        HAL_GPIO_Init(s_led_pins[i].port, &gpio);
    }

    gpio.Pin  = BOARD_BUTTON_PIN;
    gpio.Mode = GPIO_MODE_INPUT;
    gpio.Pull = GPIO_NOPULL;   /* external pull-down on the Nucleo */
    HAL_GPIO_Init(BOARD_BUTTON_PORT, &gpio);

    s_button_last_state     = false;
    s_button_last_change_ms = 0U;
}

void board_led_set(board_led_t led, bool on)
{
    if (led < BOARD_LED_COUNT)
    {
        HAL_GPIO_WritePin(s_led_pins[led].port, s_led_pins[led].pin,
                          on ? GPIO_PIN_SET : GPIO_PIN_RESET);
    }
}

void board_led_toggle(board_led_t led)
{
    if (led < BOARD_LED_COUNT)
    {
        HAL_GPIO_TogglePin(s_led_pins[led].port, s_led_pins[led].pin);
    }
}

bool board_button_was_pressed(void)
{
    const bool     pressed = (HAL_GPIO_ReadPin(BOARD_BUTTON_PORT, BOARD_BUTTON_PIN) ==
                              BOARD_BUTTON_ACTIVE_STATE);
    const uint32_t now_ms  = HAL_GetTick();

    if (pressed == s_button_last_state ||
        (now_ms - s_button_last_change_ms) < BUTTON_DEBOUNCE_MS)
    {
        return false;
    }

    s_button_last_state     = pressed;
    s_button_last_change_ms = now_ms;
    return pressed;   /* report only the press edge, not the release */
}
