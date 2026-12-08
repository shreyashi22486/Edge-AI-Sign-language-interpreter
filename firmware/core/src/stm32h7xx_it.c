/**
 * @file    stm32h7xx_it.c
 * @brief   Cortex-M7 exception handlers.
 *
 * Faults switch the red LED on and halt, so a crash is visible on the board.
 */
#include "stm32h7xx_hal.h"

#include "board_config.h"

static void fault_halt(void)
{
    __disable_irq();
    /* Write the register directly: HAL state may be corrupted at this point. */
    BOARD_LED_RED_PORT->BSRR = BOARD_LED_RED_PIN;
    for (;;)
    {
    }
}

void NMI_Handler(void)        { fault_halt(); }
void HardFault_Handler(void)  { fault_halt(); }
void MemManage_Handler(void)  { fault_halt(); }
void BusFault_Handler(void)   { fault_halt(); }
void UsageFault_Handler(void) { fault_halt(); }

void SVC_Handler(void)      {}
void DebugMon_Handler(void) {}
void PendSV_Handler(void)   {}

void SysTick_Handler(void)
{
    HAL_IncTick();
}
