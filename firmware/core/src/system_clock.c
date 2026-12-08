/**
 * @file    system_clock.c
 * @brief   480 MHz clock tree for the STM32H753 + cache and cycle-counter setup.
 *
 * PLL1: 8 MHz (HSE) / M=4 = 2 MHz  ->  x N=480 = 960 MHz VCO  ->  / P=2 = 480 MHz
 *       64 MHz (HSI) / M=32 = 2 MHz ->  same multipliers (fallback path)
 *
 * 480 MHz (VOS0) needs silicon revision V. Older revision Y parts are limited to
 * 400 MHz (VOS1), which is selected automatically from the DBGMCU revision ID.
 */
#include "system_clock.h"

#include "stm32h7xx_hal.h"

#define DWT_LOCK_ACCESS_REGISTER  0xE0001FB0UL
#define STM32H7_REVISION_V        0x2003U

void system_cpu_cache_enable(void)
{
    SCB_EnableICache();
    SCB_EnableDCache();
}

static bool silicon_supports_480mhz(void)
{
    return HAL_GetREVID() >= STM32H7_REVISION_V;
}

static void configure_voltage_scaling(bool overdrive)
{
    /* The Nucleo-H753ZI powers the core through the internal LDO. */
    HAL_PWREx_ConfigSupply(PWR_LDO_SUPPLY);

    /* VOS0 (overdrive) is required for 480 MHz; SYSCFG must be clocked first. */
    __HAL_RCC_SYSCFG_CLK_ENABLE();
    __HAL_PWR_VOLTAGESCALING_CONFIG(overdrive ? PWR_REGULATOR_VOLTAGE_SCALE0 : PWR_REGULATOR_VOLTAGE_SCALE1);
    while (!__HAL_PWR_GET_FLAG(PWR_FLAG_VOSRDY))
    {
    }
}

static bool configure_pll(system_clock_source_t source, uint32_t pll_n)
{
    RCC_OscInitTypeDef osc = {0};

    if (source == SYSTEM_CLOCK_SOURCE_HSE)
    {
        osc.OscillatorType = RCC_OSCILLATORTYPE_HSE;
        osc.HSEState       = RCC_HSE_BYPASS;
        osc.PLL.PLLSource  = RCC_PLLSOURCE_HSE;
        osc.PLL.PLLM       = 4;
    }
    else
    {
        osc.OscillatorType      = RCC_OSCILLATORTYPE_HSI;
        osc.HSIState            = RCC_HSI_DIV1;
        osc.HSICalibrationValue = RCC_HSICALIBRATION_DEFAULT;
        osc.PLL.PLLSource       = RCC_PLLSOURCE_HSI;
        osc.PLL.PLLM            = 32;
    }

    osc.PLL.PLLState  = RCC_PLL_ON;
    osc.PLL.PLLN      = pll_n;          /* 480 -> 480 MHz, 400 -> 400 MHz */
    osc.PLL.PLLP      = 2;
    osc.PLL.PLLQ      = 4;
    osc.PLL.PLLR      = 2;
    osc.PLL.PLLRGE    = RCC_PLL1VCIRANGE_1;   /* 2..4 MHz PLL input  */
    osc.PLL.PLLVCOSEL = RCC_PLL1VCOWIDE;      /* 192..960 MHz VCO    */
    osc.PLL.PLLFRACN  = 0;

    return HAL_RCC_OscConfig(&osc) == HAL_OK;
}

bool system_clock_config(system_clock_source_t *out_source)
{
    system_clock_source_t source = SYSTEM_CLOCK_SOURCE_HSE;
    const bool     full_speed = silicon_supports_480mhz();
    const uint32_t pll_n      = full_speed ? 480U : 400U;

    configure_voltage_scaling(full_speed);

    if (!configure_pll(SYSTEM_CLOCK_SOURCE_HSE, pll_n))
    {
        source = SYSTEM_CLOCK_SOURCE_HSI;
        if (!configure_pll(SYSTEM_CLOCK_SOURCE_HSI, pll_n))
        {
            return false;
        }
    }

    RCC_ClkInitTypeDef clk = {0};
    clk.ClockType = RCC_CLOCKTYPE_HCLK | RCC_CLOCKTYPE_SYSCLK | RCC_CLOCKTYPE_PCLK1 |
                    RCC_CLOCKTYPE_PCLK2 | RCC_CLOCKTYPE_D3PCLK1 | RCC_CLOCKTYPE_D1PCLK1;
    clk.SYSCLKSource   = RCC_SYSCLKSOURCE_PLLCLK;
    clk.SYSCLKDivider  = RCC_SYSCLK_DIV1;   /* CPU  480 (400) MHz */
    clk.AHBCLKDivider  = RCC_HCLK_DIV2;     /* AXI/AHB 240 MHz */
    clk.APB3CLKDivider = RCC_APB3_DIV2;     /* 120 MHz */
    clk.APB1CLKDivider = RCC_APB1_DIV2;     /* 120 MHz -> USART3 kernel clock */
    clk.APB2CLKDivider = RCC_APB2_DIV2;     /* 120 MHz */
    clk.APB4CLKDivider = RCC_APB4_DIV2;     /* 120 MHz */

    if (HAL_RCC_ClockConfig(&clk, full_speed ? FLASH_LATENCY_4 : FLASH_LATENCY_2) != HAL_OK)
    {
        return false;
    }

    if (out_source != NULL)
    {
        *out_source = source;
    }
    return true;
}

void system_cycle_counter_init(void)
{
    DCB->DEMCR |= DCB_DEMCR_TRCENA_Msk;
    /* Unlock the DWT (Cortex-M7 lock access register, not exposed by CMSIS-6). */
    *(volatile uint32_t *)DWT_LOCK_ACCESS_REGISTER = 0xC5ACCE55U;
    DWT->CYCCNT = 0U;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
}

uint32_t system_cycle_counter_read(void)
{
    return DWT->CYCCNT;
}

uint32_t system_cycles_to_us(uint32_t cycles)
{
    const uint32_t cycles_per_us = SystemCoreClock / 1000000U;
    return (cycles_per_us == 0U) ? 0U : (cycles / cycles_per_us);
}
