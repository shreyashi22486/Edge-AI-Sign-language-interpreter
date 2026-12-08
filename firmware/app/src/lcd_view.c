/**
 * @file    lcd_view.c
 * @brief   Text layout of the 16x2 LCD (see lcd_view.h).
 */
#include "lcd_view.h"

#include <stdio.h>
#include <string.h>

#define MARQUEE_GAP  "    "

static void copy_padded(char *dst, const char *src)
{
    size_t n = strlen(src);
    if (n > LCD_VIEW_COLUMNS)
    {
        n = LCD_VIEW_COLUMNS;
    }
    memcpy(dst, src, n);
    memset(dst + n, ' ', LCD_VIEW_COLUMNS - n);
    dst[LCD_VIEW_COLUMNS] = '\0';
}

void lcd_view_init(lcd_view_t *view)
{
    memset(view, 0, sizeof(*view));
}

void lcd_view_set_phrase(lcd_view_t *view, const char *phrase, uint32_t now_ms)
{
    size_t n = 0U;
    for (const char *p = phrase; *p != '\0' && n < LCD_VIEW_PHRASE_MAX; ++p)
    {
        const unsigned char ch = (unsigned char)*p;
        view->phrase[n++] = (ch >= 0x20U && ch <= 0x7DU) ? (char)ch : '?';   /* LCD ROM: ASCII */
    }
    view->phrase[n] = '\0';
    view->phrase_since_ms = now_ms;
}

void lcd_view_set_live(lcd_view_t *view, const char *class_id, const char *none_id, uint16_t permille,
                       uint32_t now_ms)
{
    view->any_frame     = true;
    view->last_frame_ms = now_ms;

    if (class_id == NULL)
    {
        copy_padded(view->live, "no hand");
        return;
    }
    if (strcmp(class_id, none_id) == 0)
    {
        copy_padded(view->live, "no sign");
        return;
    }
    char name[12];
    size_t n = 0U;
    for (; class_id[n] != '\0' && n < sizeof(name) - 1U; ++n)
    {
        name[n] = (class_id[n] == '_') ? ' ' : class_id[n];
    }
    name[n] = '\0';
    char text[LCD_VIEW_COLUMNS + 8U];
    const unsigned percent = (permille + 5U) / 10U;
    snprintf(text, sizeof(text), "%-12s%3u%%", name, percent > 100U ? 100U : percent);
    copy_padded(view->live, text);
}

void lcd_view_clear(lcd_view_t *view)
{
    view->phrase[0] = '\0';
}

void lcd_view_render(const lcd_view_t *view, uint32_t now_ms, char row0[LCD_VIEW_COLUMNS + 1U],
                     char row1[LCD_VIEW_COLUMNS + 1U])
{
    /* Row 0: phrase, scrolling if needed. */
    const size_t length = strlen(view->phrase);
    if (length == 0U)
    {
        copy_padded(row0, view->any_frame ? "Show a sign..." : "Sanket  v2");
    }
    else if (length <= LCD_VIEW_COLUMNS)
    {
        copy_padded(row0, view->phrase);
    }
    else
    {
        const size_t loop_len = length + sizeof(MARQUEE_GAP) - 1U;
        const uint32_t shown_ms = now_ms - view->phrase_since_ms;
        const size_t offset = (shown_ms < LCD_VIEW_SCROLL_PAUSE_MS)
                                  ? 0U
                                  : ((shown_ms - LCD_VIEW_SCROLL_PAUSE_MS) / LCD_VIEW_SCROLL_STEP_MS) % loop_len;
        for (size_t i = 0; i < LCD_VIEW_COLUMNS; ++i)
        {
            const size_t k = (offset + i) % loop_len;
            row0[i] = (k < length) ? view->phrase[k] : ' ';
        }
        row0[LCD_VIEW_COLUMNS] = '\0';
    }

    /* Row 1: live result, or the link state. */
    if (!view->any_frame || (now_ms - view->last_frame_ms) > LCD_VIEW_LINK_IDLE_MS)
    {
        copy_padded(row1, "waiting for PC..");
    }
    else
    {
        copy_padded(row1, view->live);
    }
}
