/**
 * @file    system_clock.h
 * @brief   Clock tree, CPU caches and cycle counter setup for the STM32H753.
 */
#ifndef SYSTEM_CLOCK_H
#define SYSTEM_CLOCK_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum
{
    SYSTEM_CLOCK_SOURCE_HSE = 0, /* 8 MHz from the ST-LINK MCO (default on Nucleo) */
    SYSTEM_CLOCK_SOURCE_HSI = 1, /* internal 64 MHz RC, used as a fallback        */
} system_clock_source_t;

/** Enables the Cortex-M7 instruction and data caches (big speed-up for inference). */
void system_cpu_cache_enable(void);

/**
 * Configures SYSCLK = 480 MHz (VOS0), AHB = 240 MHz, APBx = 120 MHz
 * (400/200/100 MHz on old revision-Y silicon).
 * Tries the HSE (bypass) first and falls back to the HSI if it does not start.
 * @return false if neither clock source could be configured.
 */
bool system_clock_config(system_clock_source_t *out_source);

/** Starts the DWT cycle counter used for microsecond timing. */
void system_cycle_counter_init(void);

/** Current value of the free-running 32-bit cycle counter. */
uint32_t system_cycle_counter_read(void);

/** Converts a cycle delta to microseconds using the current core clock. */
uint32_t system_cycles_to_us(uint32_t cycles);

#ifdef __cplusplus
}
#endif

#endif /* SYSTEM_CLOCK_H */
