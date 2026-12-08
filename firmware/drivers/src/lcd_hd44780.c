/**
 * @file    lcd_hd44780.c
 * @brief   HD44780 / JHD162A 16x2 LCD behind a PCF8574 I2C backpack, with a read-back self-test.
 *
 * Bus: software (bit-banged) I2C at ~100 kHz on PB8 = SCL, PB9 = SDA, the
 * Arduino D15/D14 pins of the Nucleo. Bit-banging keeps the driver free of
 * I2C clock/timing configuration and lets it recover a stuck bus at start-up.
 * Both pins are open-drain and 5 V-tolerant, so the backpack's pull-ups to 5 V
 * are safe; the STM32's internal pull-ups are also enabled as a fallback.
 *
 * Backpack wiring (the usual "LCM1602 IIC" board, PCF8574T / PCF8574AT):
 *   P0 = RS, P1 = R/W, P2 = E, P3 = backlight, P4..P7 = DB4..DB7.
 *
 * Every LCD nibble is sent as 3 PCF8574 writes (E low, E high, E low), i.e.
 * each edge is ~90 us apart at 100 kHz: far longer than any HD44780 timing and
 * than every instruction except Clear (1.52 ms, waited for explicitly). So the
 * driver never polls the busy flag; it reads the LCD only in the self-test.
 */
#include "lcd_hd44780.h"

#include <string.h>

#include "board_config.h"
#include "system_clock.h"

/* ---- HD44780 instruction set ------------------------------------------- */
#define CMD_CLEAR_DISPLAY     0x01U
#define CMD_ENTRY_MODE_INC    0x06U   /* cursor moves right, no display shift */
#define CMD_DISPLAY_OFF       0x08U
#define CMD_DISPLAY_ON        0x0CU   /* display on, cursor off, blink off */
#define CMD_FUNCTION_4BIT_2L  0x28U   /* 4-bit bus, 2 lines, 5x8 font */
#define CMD_SET_CGRAM_ADDR    0x40U
#define CMD_SET_DDRAM_ADDR    0x80U

#define ROW1_DDRAM_ADDR       0x40U
#define SELF_TEST_ADDR        (ROW1_DDRAM_ADDR + 0x20U)   /* off-screen RAM of row 2 */
#define CLEAR_DELAY_MS        2U

/* ---- PCF8574 port bits -------------------------------------------------- */
#define PCF_RS                0x01U
#define PCF_RW                0x02U
#define PCF_E                 0x04U
#define PCF_BACKLIGHT         0x08U
#define PCF_DATA_MASK         0xF0U

/* ---- Software I2C -------------------------------------------------------- */
#define I2C_HALF_PERIOD_NS    5000U   /* 100 kHz, the PCF8574's maximum */
#define I2C_SCL_TIMEOUT_US    1000U

static bool    s_ready;
static uint8_t s_bad_lines;
static uint8_t s_address;             /* 7-bit address of the backpack, 0 = not found */

/* ------------------------------------------------------------------------- */
/* Timing                                                                     */
/* ------------------------------------------------------------------------- */

static void delay_ns(uint32_t ns)
{
    const uint32_t cycles = (uint32_t)(((uint64_t)SystemCoreClock * ns) / 1000000000ULL) + 1U;
    const uint32_t start  = system_cycle_counter_read();
    while ((system_cycle_counter_read() - start) < cycles)
    {
    }
}

static void delay_us(uint32_t us)
{
    delay_ns(us * 1000U);
}

/* ------------------------------------------------------------------------- */
/* Bit-banged I2C master (open-drain: "high" = released, pulled up)           */
/* ------------------------------------------------------------------------- */

static void scl_release(void) { HAL_GPIO_WritePin(BOARD_LCD_I2C_SCL_PORT, BOARD_LCD_I2C_SCL_PIN, GPIO_PIN_SET); }
static void scl_low(void)     { HAL_GPIO_WritePin(BOARD_LCD_I2C_SCL_PORT, BOARD_LCD_I2C_SCL_PIN, GPIO_PIN_RESET); }
static void sda_release(void) { HAL_GPIO_WritePin(BOARD_LCD_I2C_SDA_PORT, BOARD_LCD_I2C_SDA_PIN, GPIO_PIN_SET); }
static void sda_low(void)     { HAL_GPIO_WritePin(BOARD_LCD_I2C_SDA_PORT, BOARD_LCD_I2C_SDA_PIN, GPIO_PIN_RESET); }

static bool scl_read(void)
{
    return HAL_GPIO_ReadPin(BOARD_LCD_I2C_SCL_PORT, BOARD_LCD_I2C_SCL_PIN) == GPIO_PIN_SET;
}

static bool sda_read(void)
{
    return HAL_GPIO_ReadPin(BOARD_LCD_I2C_SDA_PORT, BOARD_LCD_I2C_SDA_PIN) == GPIO_PIN_SET;
}

static void half_period(void)
{
    delay_ns(I2C_HALF_PERIOD_NS);
}

/* Releases SCL and waits for it to actually go high (no pull-up or a short
 * to GND keeps it low). */
static bool scl_high(void)
{
    scl_release();
    const uint32_t cycles_per_us = SystemCoreClock / 1000000U;
    const uint32_t start = system_cycle_counter_read();
    while (!scl_read())
    {
        if ((system_cycle_counter_read() - start) > I2C_SCL_TIMEOUT_US * cycles_per_us)
        {
            return false;
        }
    }
    return true;
}

static bool i2c_start(void)
{
    sda_release();
    if (!scl_high())
    {
        return false;
    }
    half_period();
    if (!sda_read())
    {
        return false;              /* SDA held low: bus not free */
    }
    sda_low();
    half_period();
    scl_low();
    half_period();
    return true;
}

static void i2c_stop(void)
{
    sda_low();
    half_period();
    (void)scl_high();
    half_period();
    sda_release();
    half_period();
}

/* Returns true if the slave acknowledged. */
static bool i2c_write_byte(uint8_t value)
{
    for (unsigned bit = 0; bit < 8U; ++bit)
    {
        if ((value & 0x80U) != 0U) { sda_release(); } else { sda_low(); }
        value = (uint8_t)(value << 1);
        half_period();
        if (!scl_high())
        {
            return false;
        }
        half_period();
        scl_low();
    }
    sda_release();                 /* let the slave drive ACK */
    half_period();
    if (!scl_high())
    {
        return false;
    }
    const bool ack = !sda_read();
    half_period();
    scl_low();
    return ack;
}

static uint8_t i2c_read_byte(bool ack)
{
    uint8_t value = 0U;
    sda_release();
    for (unsigned bit = 0; bit < 8U; ++bit)
    {
        half_period();
        (void)scl_high();
        value = (uint8_t)((value << 1) | (sda_read() ? 1U : 0U));
        half_period();
        scl_low();
    }
    if (ack) { sda_low(); } else { sda_release(); }
    half_period();
    (void)scl_high();
    half_period();
    scl_low();
    sda_release();
    return value;
}

/* Frees a bus left mid-transfer (e.g. reset during a write): up to 9 clocks
 * until the slave releases SDA, then a STOP. */
static void i2c_bus_recover(void)
{
    sda_release();
    for (unsigned i = 0; i < 9U && !sda_read(); ++i)
    {
        scl_low();
        half_period();
        (void)scl_high();
        half_period();
    }
    i2c_stop();
}

static bool i2c_probe(uint8_t address)
{
    const bool ok = i2c_start() && i2c_write_byte((uint8_t)(address << 1));
    i2c_stop();
    return ok;
}

static void i2c_gpio_init(void)
{
    __HAL_RCC_GPIOB_CLK_ENABLE();
    scl_release();
    sda_release();

    GPIO_InitTypeDef gpio = {0};
    gpio.Mode  = GPIO_MODE_OUTPUT_OD;
    gpio.Pull  = GPIO_PULLUP;               /* fallback; the backpack has its own pull-ups */
    gpio.Speed = GPIO_SPEED_FREQ_LOW;       /* slow edges: less ringing on jumper wires */
    gpio.Pin = BOARD_LCD_I2C_SCL_PIN;  HAL_GPIO_Init(BOARD_LCD_I2C_SCL_PORT, &gpio);
    gpio.Pin = BOARD_LCD_I2C_SDA_PIN;  HAL_GPIO_Init(BOARD_LCD_I2C_SDA_PORT, &gpio);
    delay_us(10);
}

/* ------------------------------------------------------------------------- */
/* PCF8574 + HD44780                                                          */
/* ------------------------------------------------------------------------- */

/* One I2C transaction writing `count` port values. */
static bool pcf_write(const uint8_t *values, unsigned count)
{
    bool ok = i2c_start() && i2c_write_byte((uint8_t)(s_address << 1));
    for (unsigned i = 0; ok && i < count; ++i)
    {
        ok = i2c_write_byte(values[i]);
    }
    i2c_stop();
    return ok;
}

static bool pcf_read(uint8_t *value)
{
    const bool ok = i2c_start() && i2c_write_byte((uint8_t)((s_address << 1) | 1U));
    if (ok)
    {
        *value = i2c_read_byte(false);
    }
    i2c_stop();
    return ok;
}

/* Appends the 3 port values that clock one nibble into the LCD. */
static unsigned put_nibble(uint8_t *out, uint8_t nibble, uint8_t control)
{
    const uint8_t port = (uint8_t)(((nibble & 0x0FU) << 4) | control | PCF_BACKLIGHT);
    out[0] = port;                 /* RS/data set-up with E low */
    out[1] = port | PCF_E;         /* E pulse */
    out[2] = port;                 /* E falls: the LCD latches the nibble */
    return 3U;
}

static unsigned put_byte(uint8_t *out, bool rs, uint8_t value)
{
    const uint8_t control = rs ? PCF_RS : 0U;
    unsigned n = put_nibble(out, value >> 4, control);
    n += put_nibble(out + n, value & 0x0FU, control);
    return n;
}

static bool write_nibble(uint8_t nibble)
{
    uint8_t buf[3];
    return pcf_write(buf, put_nibble(buf, nibble, 0U));
}

static bool command(uint8_t cmd)
{
    uint8_t buf[6];
    return pcf_write(buf, put_byte(buf, false, cmd));
}

static bool data(uint8_t value)
{
    uint8_t buf[6];
    return pcf_write(buf, put_byte(buf, true, value));
}

static bool clear_display(void)
{
    const bool ok = command(CMD_CLEAR_DISPLAY);
    HAL_Delay(CLEAR_DELAY_MS);
    return ok;
}

/* Reads one LCD nibble: data lines released high (PCF8574 quasi-inputs),
 * R/W = 1, E pulsed while the PCF8574 port is read. */
static bool read_nibble(bool rs, uint8_t *nibble)
{
    const uint8_t idle = (uint8_t)(PCF_DATA_MASK | PCF_RW | PCF_BACKLIGHT | (rs ? PCF_RS : 0U));
    const uint8_t high = (uint8_t)(idle | PCF_E);
    uint8_t port = 0U;
    bool ok = pcf_write(&high, 1U);
    ok = ok && pcf_read(&port);
    ok = pcf_write(&idle, 1U) && ok;
    *nibble = (uint8_t)(port >> 4);
    return ok;
}

static bool read_byte(bool rs, uint8_t *value)
{
    uint8_t high = 0U;
    uint8_t low  = 0U;
    const bool ok = read_nibble(rs, &high) && read_nibble(rs, &low);
    const uint8_t idle = PCF_BACKLIGHT;     /* back to write mode, E low */
    (void)pcf_write(&idle, 1U);
    *value = (uint8_t)((high << 4) | low);
    return ok;
}

/* Writes bytes to off-screen display RAM and reads them back. Each data line
 * carries both a 0 and a 1 in every pattern pair, so a backpack whose pins
 * are not in the usual order shows up as mismatching lines, and an LCD that
 * never drives the bus reads back as all ones. */
static lcd_status_t self_test(void)
{
    static const uint8_t patterns[] = { 0x5AU, 0xA5U, 0x0FU, 0xF0U, 0x3CU, 0xC3U };
    uint8_t all_ones = 0xFFU;
    s_bad_lines = 0U;

    bool ok = command(CMD_SET_DDRAM_ADDR | SELF_TEST_ADDR);
    for (unsigned i = 0; ok && i < sizeof(patterns); ++i)
    {
        ok = data(patterns[i]);
    }
    ok = ok && command(CMD_SET_DDRAM_ADDR | SELF_TEST_ADDR);
    for (unsigned i = 0; ok && i < sizeof(patterns); ++i)
    {
        uint8_t got = 0U;
        ok = read_byte(true, &got);              /* reading data RAM advances the address */
        const uint8_t diff = got ^ patterns[i];
        all_ones &= got;
        s_bad_lines |= (uint8_t)((diff | (diff >> 4)) & 0x0FU);
    }
    if (!ok)
    {
        return LCD_ERR_NO_I2C;                   /* the backpack stopped answering */
    }
    if (all_ones == 0xFFU)
    {
        s_bad_lines = 0x0FU;
        return LCD_ERR_NO_RESPONSE;
    }
    return (s_bad_lines == 0U) ? LCD_OK : LCD_ERR_DATA_LINES;
}

static bool find_backpack(void)
{
    /* 0x27 (PCF8574T) and 0x3F (PCF8574AT) are the factory settings; then
     * every other address the A0..A2 solder pads can select. */
    static const uint8_t first[] = { 0x27U, 0x3FU };
    for (unsigned i = 0; i < sizeof(first); ++i)
    {
        if (i2c_probe(first[i]))
        {
            s_address = first[i];
            return true;
        }
    }
    for (uint8_t a = 0x20U; a <= 0x3FU; ++a)
    {
        if ((a <= 0x27U || a >= 0x38U) && i2c_probe(a))
        {
            s_address = a;
            return true;
        }
    }
    s_address = 0U;
    return false;
}

/* ------------------------------------------------------------------------- */
/* Public API                                                                 */
/* ------------------------------------------------------------------------- */

lcd_status_t lcd_init(void)
{
    s_ready = false;
    s_bad_lines = 0U;
    i2c_gpio_init();
    i2c_bus_recover();
    HAL_Delay(50);                         /* > 40 ms after the LCD's supply is up */

    if (!find_backpack())
    {
        return LCD_ERR_NO_I2C;
    }

    /* "Initialising by instruction" (HD44780U datasheet, figure 24): forces 8-bit
     * mode three times whatever state the LCD was left in, then switches to 4-bit. */
    bool ok = write_nibble(0x3U); HAL_Delay(5);
    ok = ok && write_nibble(0x3U); delay_us(150);
    ok = ok && write_nibble(0x3U); delay_us(150);
    ok = ok && write_nibble(0x2U); delay_us(150);

    ok = ok && command(CMD_FUNCTION_4BIT_2L);
    ok = ok && command(CMD_DISPLAY_OFF);
    ok = ok && clear_display();
    ok = ok && command(CMD_ENTRY_MODE_INC);
    if (!ok)
    {
        return LCD_ERR_NO_I2C;
    }

    const lcd_status_t status = self_test();
    if (status == LCD_ERR_NO_I2C)
    {
        return status;
    }
    /* Even if the read-back fails, writing may still work (some backpacks do
     * not wire R/W): turn the display on anyway and report the problem. */
    (void)clear_display();
    (void)command(CMD_DISPLAY_ON);
    s_ready = true;
    return status;
}

uint8_t lcd_bad_data_lines(void)
{
    return s_bad_lines;
}

uint8_t lcd_i2c_address(void)
{
    return s_address;
}

bool lcd_is_ready(void)
{
    return s_ready;
}

void lcd_clear(void)
{
    if (s_ready)
    {
        (void)clear_display();
    }
}

void lcd_write_row(uint8_t row, const char *text)
{
    if (!s_ready || row >= LCD_ROWS)
    {
        return;
    }
    /* The whole row in one I2C transaction: address command + 16 characters. */
    uint8_t buf[6U * (1U + LCD_COLUMNS)];
    unsigned n = put_byte(buf, false, (uint8_t)(CMD_SET_DDRAM_ADDR | (row ? ROW1_DDRAM_ADDR : 0x00U)));
    const size_t length = (text != NULL) ? strlen(text) : 0U;
    for (unsigned col = 0; col < LCD_COLUMNS; ++col)
    {
        char ch = (col < length) ? text[col] : ' ';
        if ((uint8_t)ch >= 8U && ((uint8_t)ch < 0x20U || (uint8_t)ch > 0x7DU))
        {
            ch = '?';                      /* 0..7 are the custom characters */
        }
        n += put_byte(buf + n, true, (uint8_t)ch);
    }
    (void)pcf_write(buf, n);
}

void lcd_define_char(uint8_t code, const uint8_t rows[8])
{
    if (!s_ready || code > 7U)
    {
        return;
    }
    (void)command((uint8_t)(CMD_SET_CGRAM_ADDR | (code << 3)));
    for (unsigned i = 0; i < 8U; ++i)
    {
        (void)data(rows[i] & 0x1FU);
    }
    (void)command(CMD_SET_DDRAM_ADDR);
}

const char *lcd_status_string(lcd_status_t status)
{
    switch (status)
    {
        case LCD_OK:              return "ok";
        case LCD_ERR_NO_I2C:      return "no I2C reply (check SDA->D14, SCL->D15, VCC->5V, GND)";
        case LCD_ERR_NO_RESPONSE: return "I2C board found but the LCD does not answer (display still enabled)";
        case LCD_ERR_DATA_LINES:  return "LCD data does not read back (display still enabled)";
        default:                  return "unknown";
    }
}
