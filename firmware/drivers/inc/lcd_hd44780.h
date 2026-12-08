/**
 * @file    lcd_hd44780.h
 * @brief   Driver for HD44780-compatible 16x2 character LCDs (JHD162A) behind a
 *          PCF8574 I2C backpack.
 *
 * Uses 2 GPIOs as a software I2C bus (SCL, SDA, see board_config.h). At
 * start-up lcd_init() finds the backpack's address, initialises the LCD, then
 * writes test patterns into the display memory and reads them back to check
 * that the backpack and LCD really work together.
 */
#ifndef LCD_HD44780_H
#define LCD_HD44780_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LCD_COLUMNS  16U
#define LCD_ROWS     2U

typedef enum
{
    LCD_OK = 0,
    LCD_ERR_NO_I2C,        /* nothing answers on I2C: SDA/SCL/5V/GND wire, or backpack not powered  */
    LCD_ERR_NO_RESPONSE,   /* backpack answers, LCD never drives the bus (reads all ones)           */
    LCD_ERR_DATA_LINES,    /* some DB4..DB7 lines do not read back (see lcd_bad_data_lines())      */
} lcd_status_t;

/** Initialises the GPIOs and the LCD, then runs the wiring self-test. */
lcd_status_t lcd_init(void);

/** Bit k set = data line DB(4+k) failed the self-test. */
uint8_t lcd_bad_data_lines(void);

/** 7-bit I2C address of the backpack found by lcd_init() (0 = none). */
uint8_t lcd_i2c_address(void);

/** true once lcd_init() reached the LCD (also after a failed read-back, which is
 *  reported but not fatal); all drawing calls are no-ops otherwise. */
bool lcd_is_ready(void);

void lcd_clear(void);

/** Writes exactly LCD_COLUMNS characters of row (0 or 1), padding with spaces.
 *  Characters outside printable ASCII are shown as '?'. */
void lcd_write_row(uint8_t row, const char *text);

/** Defines one of the 8 custom 5x8 characters (codes 0..7). */
void lcd_define_char(uint8_t code, const uint8_t rows[8]);

const char *lcd_status_string(lcd_status_t status);

#ifdef __cplusplus
}
#endif

#endif /* LCD_HD44780_H */
