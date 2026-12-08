/**
 * @file    board_config.h
 * @brief   Pin map of the NUCLEO-H753ZI (MB1364) used by the Gesture Translator.
 *
 * All values come from the NUCLEO-H753ZI user manual (UM2407):
 *   - LD1 (green)  : PB0
 *   - LD2 (yellow) : PE1
 *   - LD3 (red)    : PB14
 *   - B1  (blue user button) : PC13, active HIGH
 *   - ST-LINK V3 Virtual COM Port : USART3, TX = PD8, RX = PD9 (AF7)
 */
#ifndef BOARD_CONFIG_H
#define BOARD_CONFIG_H

#include "stm32h7xx_hal.h"

#define BOARD_NAME                  "NUCLEO-H753ZI"

/* ---- User LEDs ---------------------------------------------------------- */
#define BOARD_LED_GREEN_PORT        GPIOB
#define BOARD_LED_GREEN_PIN         GPIO_PIN_0
#define BOARD_LED_YELLOW_PORT       GPIOE
#define BOARD_LED_YELLOW_PIN        GPIO_PIN_1
#define BOARD_LED_RED_PORT          GPIOB
#define BOARD_LED_RED_PIN           GPIO_PIN_14

/* ---- User button B1 ----------------------------------------------------- */
#define BOARD_BUTTON_PORT           GPIOC
#define BOARD_BUTTON_PIN            GPIO_PIN_13
#define BOARD_BUTTON_ACTIVE_STATE   GPIO_PIN_SET

/* ---- ST-LINK Virtual COM Port (USB serial to the laptop) ---------------- */
#define BOARD_VCP_USART             USART3
#define BOARD_VCP_GPIO_PORT         GPIOD
#define BOARD_VCP_TX_PIN            GPIO_PIN_8
#define BOARD_VCP_RX_PIN            GPIO_PIN_9
#define BOARD_VCP_GPIO_AF           GPIO_AF7_USART3

/* ---- 16x2 character LCD (JHD162A) on a PCF8574 I2C backpack -------------
 * Software I2C on the Arduino-style ZIO socket CN7 (black female header):
 *   SCL = PB8 = pin labelled D15 / SCL,  SDA = PB9 = pin labelled D14 / SDA.
 * Backpack VCC -> 5V and GND -> GND on the power socket CN8. PB8/PB9 are
 * 5 V-tolerant, so the backpack's pull-ups to 5 V are safe.
 * See docs/board_setup_guide.md. */
#define BOARD_LCD_I2C_SCL_PORT      GPIOB      /* backpack SCL -> D15 */
#define BOARD_LCD_I2C_SCL_PIN       GPIO_PIN_8
#define BOARD_LCD_I2C_SDA_PORT      GPIOB      /* backpack SDA -> D14 */
#define BOARD_LCD_I2C_SDA_PIN       GPIO_PIN_9

#endif /* BOARD_CONFIG_H */
