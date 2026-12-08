/**
 * @file    vcp_uart.c
 * @brief   USART3 driver for the ST-LINK Virtual COM Port: interrupt-driven receive
 *          into a ring buffer, blocking transmit.
 */
#include "vcp_uart.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "board_config.h"

#define VCP_TX_TIMEOUT_MS      100U
#define VCP_PRINTF_BUFFER_LEN  256U
#define VCP_RX_RING_LEN        4096U          /* power of two; > the largest burst between reads */
#define VCP_RX_IRQ_PRIORITY    1U

static UART_HandleTypeDef s_vcp_uart;

/* Receive ring buffer, filled by USART3_IRQHandler: the main loop can spend
 * a few milliseconds updating the LCD without losing incoming bytes. */
static uint8_t           s_rx_ring[VCP_RX_RING_LEN];
static volatile uint32_t s_rx_head;            /* written by the interrupt only */
static volatile uint32_t s_rx_tail;            /* written by the main loop only */
static volatile uint8_t  s_rx_error;           /* 0, VCP_UART_OVERRUN or VCP_UART_ERROR */

void USART3_IRQHandler(void)
{
    USART_TypeDef *const usart = BOARD_VCP_USART;
    uint32_t isr = usart->ISR;

    while ((isr & USART_ISR_RXNE_RXFNE) != 0U)
    {
        const uint8_t  byte = (uint8_t)usart->RDR;
        const uint32_t head = s_rx_head;
        if ((head - s_rx_tail) < VCP_RX_RING_LEN)
        {
            s_rx_ring[head & (VCP_RX_RING_LEN - 1U)] = byte;
            s_rx_head = head + 1U;
        }
        else
        {
            s_rx_error = VCP_UART_OVERRUN;         /* ring full: the main loop fell behind */
        }
        isr = usart->ISR;
    }
    if ((isr & USART_ISR_ORE) != 0U)
    {
        usart->ICR = USART_ICR_ORECF;
        s_rx_error = VCP_UART_OVERRUN;
    }
    if ((isr & (USART_ISR_FE | USART_ISR_NE | USART_ISR_PE)) != 0U)
    {
        usart->ICR = USART_ICR_FECF | USART_ICR_NECF | USART_ICR_PECF;
        s_rx_error = VCP_UART_ERROR;
    }
}

/* Called by HAL_UART_Init(): clocks and pins of USART3. */
void HAL_UART_MspInit(UART_HandleTypeDef *huart)
{
    if (huart->Instance != BOARD_VCP_USART)
    {
        return;
    }

    __HAL_RCC_USART3_CLK_ENABLE();
    __HAL_RCC_GPIOD_CLK_ENABLE();

    GPIO_InitTypeDef gpio = {0};
    gpio.Pin       = BOARD_VCP_TX_PIN | BOARD_VCP_RX_PIN;
    gpio.Mode      = GPIO_MODE_AF_PP;
    gpio.Pull      = GPIO_PULLUP;
    gpio.Speed     = GPIO_SPEED_FREQ_VERY_HIGH;
    gpio.Alternate = BOARD_VCP_GPIO_AF;
    HAL_GPIO_Init(BOARD_VCP_GPIO_PORT, &gpio);
}

bool vcp_uart_init(uint32_t baud_rate)
{
    s_vcp_uart.Instance                    = BOARD_VCP_USART;
    s_vcp_uart.Init.BaudRate               = baud_rate;
    s_vcp_uart.Init.WordLength             = UART_WORDLENGTH_8B;
    s_vcp_uart.Init.StopBits               = UART_STOPBITS_1;
    s_vcp_uart.Init.Parity                 = UART_PARITY_NONE;
    s_vcp_uart.Init.Mode                   = UART_MODE_TX_RX;
    s_vcp_uart.Init.HwFlowCtl              = UART_HWCONTROL_NONE;
    s_vcp_uart.Init.OverSampling           = UART_OVERSAMPLING_16;
    s_vcp_uart.Init.OneBitSampling         = UART_ONE_BIT_SAMPLE_ENABLE;
    s_vcp_uart.Init.ClockPrescaler         = UART_PRESCALER_DIV1;
    s_vcp_uart.AdvancedInit.AdvFeatureInit = UART_ADVFEATURE_NO_INIT;

    if (HAL_UART_Init(&s_vcp_uart) != HAL_OK)
    {
        return false;
    }

    /* The 16-byte RX FIFO absorbs short gaps while we copy bytes out. */
    if (HAL_UARTEx_SetRxFifoThreshold(&s_vcp_uart, UART_RXFIFO_THRESHOLD_1_8) != HAL_OK ||
        HAL_UARTEx_SetTxFifoThreshold(&s_vcp_uart, UART_TXFIFO_THRESHOLD_1_8) != HAL_OK ||
        HAL_UARTEx_EnableFifoMode(&s_vcp_uart) != HAL_OK)
    {
        return false;
    }

    s_rx_head = s_rx_tail = 0U;
    s_rx_error = 0U;
    SET_BIT(BOARD_VCP_USART->CR1, USART_CR1_RXNEIE_RXFNEIE);   /* + overrun, which shares the line */
    SET_BIT(BOARD_VCP_USART->CR3, USART_CR3_EIE);              /* framing / noise errors */
    HAL_NVIC_SetPriority(USART3_IRQn, VCP_RX_IRQ_PRIORITY, 0U);
    HAL_NVIC_EnableIRQ(USART3_IRQn);
    return true;
}

vcp_uart_status_t vcp_uart_read(uint8_t *dst, size_t length, uint32_t inter_byte_timeout_ms)
{
    for (size_t i = 0; i < length; ++i)
    {
        const uint32_t wait_start_ms = HAL_GetTick();

        while (s_rx_head == s_rx_tail)
        {
            if (s_rx_error != 0U)
            {
                const vcp_uart_status_t error = (vcp_uart_status_t)s_rx_error;
                s_rx_error = 0U;
                return error;
            }
            if ((HAL_GetTick() - wait_start_ms) > inter_byte_timeout_ms)
            {
                return VCP_UART_TIMEOUT;
            }
        }
        dst[i] = s_rx_ring[s_rx_tail & (VCP_RX_RING_LEN - 1U)];
        s_rx_tail = s_rx_tail + 1U;
    }
    return VCP_UART_OK;
}

size_t vcp_uart_rx_available(void)
{
    return (size_t)(s_rx_head - s_rx_tail);
}

void vcp_uart_write(const uint8_t *src, size_t length)
{
    /* HAL takes a uint16_t length: send large buffers in chunks. */
    while (length > 0U)
    {
        const uint16_t chunk = (length > 0xFFFFU) ? 0xFFFFU : (uint16_t)length;
        (void)HAL_UART_Transmit(&s_vcp_uart, (uint8_t *)src, chunk,
                                VCP_TX_TIMEOUT_MS + chunk / 64U);
        src    += chunk;
        length -= chunk;
    }
}

void vcp_uart_write_string(const char *text)
{
    vcp_uart_write((const uint8_t *)text, strlen(text));
}

void vcp_uart_printf(const char *format, ...)
{
    char buffer[VCP_PRINTF_BUFFER_LEN];

    va_list args;
    va_start(args, format);
    const int written = vsnprintf(buffer, sizeof(buffer), format, args);
    va_end(args);

    if (written > 0)
    {
        const size_t length = ((size_t)written < sizeof(buffer)) ? (size_t)written
                                                                 : sizeof(buffer) - 1U;
        vcp_uart_write((const uint8_t *)buffer, length);
    }
}
