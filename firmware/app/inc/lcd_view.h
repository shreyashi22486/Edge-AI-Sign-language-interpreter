/**
 * @file    lcd_view.h
 * @brief   What the 16x2 LCD shows (pure logic, no hardware: also built for the PC tests).
 *
 *   row 0  the last translated phrase, scrolling when longer than 16 characters
 *          ("Show a sign..." until the first one)
 *   row 1  live view of the current frame: "thank you    97%", "no sign", "no hand",
 *          or "waiting for PC.." when the laptop has stopped sending
 *
 * The website's "On the board" tab draws the same thing (static/app.js, lcdRows()).
 */
#ifndef LCD_VIEW_H
#define LCD_VIEW_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LCD_VIEW_COLUMNS          16U
#define LCD_VIEW_PHRASE_MAX       47U
#define LCD_VIEW_SCROLL_PAUSE_MS  1500U   /* phrase start stays still this long */
#define LCD_VIEW_SCROLL_STEP_MS   300U    /* then moves one character per step */
#define LCD_VIEW_LINK_IDLE_MS     3000U   /* no frame for this long -> "waiting for PC.." */

typedef struct
{
    char     phrase[LCD_VIEW_PHRASE_MAX + 1U];
    uint32_t phrase_since_ms;
    char     live[LCD_VIEW_COLUMNS + 1U];
    uint32_t last_frame_ms;
    bool     any_frame;
} lcd_view_t;

void lcd_view_init(lcd_view_t *view);

/** A phrase was committed (shown on row 0 until the next one). */
void lcd_view_set_phrase(lcd_view_t *view, const char *phrase, uint32_t now_ms);

/** Result of one frame. class_id NULL = no hand in view; none_id = "none" class id. */
void lcd_view_set_live(lcd_view_t *view, const char *class_id, const char *none_id, uint16_t permille,
                       uint32_t now_ms);

/** Clears the phrase (button B1). */
void lcd_view_clear(lcd_view_t *view);

/** Renders both rows as exactly 16 characters each (+ NUL). */
void lcd_view_render(const lcd_view_t *view, uint32_t now_ms, char row0[LCD_VIEW_COLUMNS + 1U],
                     char row1[LCD_VIEW_COLUMNS + 1U]);

#ifdef __cplusplus
}
#endif

#endif /* LCD_VIEW_H */
