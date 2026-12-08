/**
 * @file    vcp_uart.h
 * @brief   USART3 <-> ST-LINK Virtual COM Port: the USB serial link to the laptop.
 *
 * Reception is done by polling the USART registers (with the 16-byte hardware
 * FIFO enabled). The protocol is strictly request/response, so the MCU is
 * always waiting in vcp_uart_read() while the laptop is sending; no DMA (and
 * therefore no D-cache maintenance) is needed.
 */
#ifndef VCP_UART_H
#define VCP_UART_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum
{
    VCP_UART_OK = 0,
    VCP_UART_TIMEOUT,
    VCP_UART_OVERRUN,
    VCP_UART_ERROR,
} vcp_uart_status_t;

bool vcp_uart_init(uint32_t baud_rate);

/**
 * Reads exactly @p length bytes.
 * @param inter_byte_timeout_ms  maximum silence allowed between two bytes.
 */
vcp_uart_status_t vcp_uart_read(uint8_t *dst, size_t length, uint32_t inter_byte_timeout_ms);

/** Bytes received and not read yet (the receive side is interrupt-driven). */
size_t vcp_uart_rx_available(void);

void vcp_uart_write(const uint8_t *src, size_t length);
void vcp_uart_write_string(const char *text);

/** printf-style write (integer formats only: newlib-nano without float printf). */
void vcp_uart_printf(const char *format, ...) __attribute__((format(printf, 1, 2)));

#ifdef __cplusplus
}
#endif

#endif /* VCP_UART_H */
