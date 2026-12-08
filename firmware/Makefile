# =============================================================================
# Gesture Translator firmware - NUCLEO-H753ZI (STM32H753ZI, Cortex-M7 @ 480 MHz)
#
#   make                      build build/gesture_translator.{elf,bin,hex}
#   make flash                copy the .bin onto the Nucleo's ST-LINK USB drive
#   make clean
#
# Options:
#   TOOLCHAIN_DIR=/path       Arm GNU toolchain root (default: arm-none-eabi-* on PATH,
#                             or ../tools/arm-gnu-toolchain-* if present)
#   BAUD=2000000              serial baud rate (must match the laptop's --baud)
#   OPT=-O2                   optimisation level
#   NUCLEO_DRIVE=/Volumes/NOD_H753ZI   mount point used by `make flash`
# =============================================================================

TARGET    := gesture_translator
BUILD_DIR := build
OPT       ?= -O2
BAUD      ?= 921600

# ---- Toolchain ---------------------------------------------------------------
LOCAL_TOOLCHAIN := $(firstword $(wildcard ../tools/arm-gnu-toolchain-*/bin))
ifneq ($(TOOLCHAIN_DIR),)
  TOOLCHAIN_PREFIX := $(TOOLCHAIN_DIR)/bin/arm-none-eabi-
else ifneq ($(shell command -v arm-none-eabi-gcc 2>/dev/null),)
  TOOLCHAIN_PREFIX := arm-none-eabi-
else ifneq ($(LOCAL_TOOLCHAIN),)
  TOOLCHAIN_PREFIX := $(LOCAL_TOOLCHAIN)/arm-none-eabi-
else
  TOOLCHAIN_PREFIX := arm-none-eabi-
endif

CC      := $(TOOLCHAIN_PREFIX)gcc
CXX     := $(TOOLCHAIN_PREFIX)g++
AS      := $(TOOLCHAIN_PREFIX)gcc -x assembler-with-cpp
OBJCOPY := $(TOOLCHAIN_PREFIX)objcopy
SIZE    := $(TOOLCHAIN_PREFIX)size

# ---- Third-party paths --------------------------------------------------------
THIRD_PARTY  := third_party
HAL_DIR      := $(THIRD_PARTY)/stm32h7xx_hal_driver
DEVICE_DIR   := $(THIRD_PARTY)/cmsis_device_h7
CMSIS_CORE   := $(THIRD_PARTY)/cmsis_core
CMSIS_NN_DIR := $(THIRD_PARTY)/cmsis_nn
FLATBUF_DIR  := $(THIRD_PARTY)/flatbuffers
TFLM_DIR     := $(THIRD_PARTY)/tflite_micro

ifeq ($(wildcard $(TFLM_DIR)/tensorflow),)
  $(error Third-party sources missing: run ../scripts/fetch_firmware_deps.sh first)
endif

# ---- Project sources ----------------------------------------------------------
APP_C_SRCS := \
  $(wildcard core/src/*.c) \
  $(wildcard drivers/src/*.c) \
  $(wildcard app/src/*.c)
APP_CXX_SRCS := $(wildcard ml/src/*.cc)

# ---- STM32 HAL + CMSIS device --------------------------------------------------
HAL_MODULES := hal hal_cortex hal_rcc hal_rcc_ex hal_gpio hal_pwr hal_pwr_ex \
               hal_flash hal_flash_ex hal_uart hal_uart_ex hal_dma hal_dma_ex \
               hal_mdma hal_exti
HAL_SRCS := $(addprefix $(HAL_DIR)/Src/stm32h7xx_,$(addsuffix .c,$(HAL_MODULES)))
DEVICE_SRCS := $(DEVICE_DIR)/Source/Templates/system_stm32h7xx.c
STARTUP_SRC := $(DEVICE_DIR)/Source/Templates/gcc/startup_stm32h753xx.s

# ---- TensorFlow Lite Micro (source list taken from TFLM's own sources.inc) ------
TENSORFLOW_ROOT := $(TFLM_DIR)/
include $(TFLM_DIR)/tensorflow/lite/micro/tools/make/sources.inc

TFLM_MICRO_DIR := $(TFLM_DIR)/tensorflow/lite/micro

# Core runtime, with the cortex_m_generic platform files replacing the defaults.
TFLM_PLATFORM_SRCS := $(wildcard $(TFLM_MICRO_DIR)/cortex_m_generic/*.cc)
TFLM_CORE_SRCS := $(filter-out $(MICROLITE_TEST_SRCS) $(MICROLITE_BENCHMARK_SRCS),$(MICROLITE_CC_BASE_SRCS))
TFLM_CORE_SRCS := $(filter-out $(addprefix $(TFLM_MICRO_DIR)/,$(notdir $(TFLM_PLATFORM_SRCS))),$(TFLM_CORE_SRCS))
TFLM_CORE_SRCS += $(TFLM_PLATFORM_SRCS)

# Kernels, with the CMSIS-NN optimised versions replacing the reference ones.
TFLM_CMSIS_KERNEL_SRCS := $(wildcard $(TFLM_MICRO_DIR)/kernels/cmsis_nn/*.cc)
TFLM_KERNEL_SRCS := $(filter $(TFLM_MICRO_DIR)/kernels/%,$(MICROLITE_CC_KERNEL_SRCS))
TFLM_KERNEL_SRCS := $(filter-out $(addprefix $(TFLM_MICRO_DIR)/kernels/,$(notdir $(TFLM_CMSIS_KERNEL_SRCS))),$(TFLM_KERNEL_SRCS))
TFLM_KERNEL_SRCS += $(TFLM_CMSIS_KERNEL_SRCS)

# CMSIS-NN int8 kernels (float variants disabled, as in TFLM's cmsis_nn.inc).
CMSIS_NN_SRCS := $(shell find $(CMSIS_NN_DIR)/Source -name "*.c")
CMSIS_NN_SRCS := $(filter-out %_f16.c %_f32.c %/arm_nntables_flt.c,$(CMSIS_NN_SRCS))

# ---- Flags ---------------------------------------------------------------------
CPU_FLAGS := -mcpu=cortex-m7 -mthumb -mfpu=fpv5-d16 -mfloat-abi=hard

DEFINES := \
  -DSTM32H753xx -DUSE_HAL_DRIVER -DCORE_CM7 \
  -DAPP_VCP_BAUD_RATE=$(BAUD)U \
  -DTF_LITE_MCU_DEBUG_LOG -DTFLM_REMOVE_VIRTUAL_DELETE -DTF_LITE_DISABLE_X86_NEON \
  -DFLATBUFFERS_LOCALE_INDEPENDENT=0 -DFLATBUFFERS_PREFER_PRINTF=1 \
  -DCMSIS_NN -DARM_NN_ENABLE_F16=0 -DARM_NN_ENABLE_F32=0 \
  -DCMSIS_DEVICE_ARM_CORTEX_M_XX_HEADER_FILE=\"stm32h7xx.h\" \
  -DNDEBUG

INCLUDES := \
  -Icore/inc -Idrivers/inc -Iapp/inc -Iml/inc \
  -I$(HAL_DIR)/Inc \
  -I$(DEVICE_DIR)/Include \
  -I$(CMSIS_CORE)/Include \
  -I$(TFLM_DIR) \
  -I$(FLATBUF_DIR)/include \
  -I$(CMSIS_NN_DIR) -I$(CMSIS_NN_DIR)/Include

COMMON_FLAGS := $(CPU_FLAGS) $(OPT) $(DEFINES) $(INCLUDES) \
  -ffunction-sections -fdata-sections -fno-unwind-tables -fno-asynchronous-unwind-tables \
  -fmessage-length=0 -MMD -MP

# Strict warnings for our own code only; third-party code builds with its defaults.
APP_WARNINGS := -Wall -Wextra -Wshadow -Wdouble-promotion -Wno-unused-parameter

CFLAGS   := $(COMMON_FLAGS) -std=c17
CXXFLAGS := $(COMMON_FLAGS) -std=c++17 -fno-rtti -fno-exceptions -fno-threadsafe-statics \
            -fno-use-cxa-atexit -Wno-type-limits

LDSCRIPT := linker/stm32h753zitx_flash.ld
LDFLAGS  := $(CPU_FLAGS) -T$(LDSCRIPT) -specs=nano.specs \
            -Wl,--gc-sections -Wl,-Map=$(BUILD_DIR)/$(TARGET).map,--cref \
            -Wl,--print-memory-usage -Wl,--no-warn-rwx-segments
LDLIBS   := -lm -lstdc++ -lc

# ---- Objects -------------------------------------------------------------------
APP_OBJS   := $(addprefix $(BUILD_DIR)/,$(APP_C_SRCS:.c=.o) $(APP_CXX_SRCS:.cc=.o))
THIRD_OBJS := $(addprefix $(BUILD_DIR)/, \
                $(HAL_SRCS:.c=.o) $(DEVICE_SRCS:.c=.o) $(STARTUP_SRC:.s=.o) \
                $(CMSIS_NN_SRCS:.c=.o) \
                $(TFLM_CORE_SRCS:.cc=.o) $(TFLM_KERNEL_SRCS:.cc=.o))
OBJS := $(APP_OBJS) $(THIRD_OBJS)

ELF := $(BUILD_DIR)/$(TARGET).elf
BIN := $(BUILD_DIR)/$(TARGET).bin
HEX := $(BUILD_DIR)/$(TARGET).hex

# ---- Rules ---------------------------------------------------------------------
.PHONY: all clean flash size print-sources

all: $(BIN) $(HEX) size

$(APP_OBJS): EXTRA_FLAGS := $(APP_WARNINGS)

$(BUILD_DIR)/%.o: %.c
	@mkdir -p $(dir $@)
	@echo "  CC   $<"
	@$(CC) $(CFLAGS) $(EXTRA_FLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: %.cc
	@mkdir -p $(dir $@)
	@echo "  CXX  $<"
	@$(CXX) $(CXXFLAGS) $(EXTRA_FLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: %.s
	@mkdir -p $(dir $@)
	@echo "  AS   $<"
	@$(AS) $(CPU_FLAGS) -c $< -o $@

$(ELF): $(OBJS) $(LDSCRIPT)
	@echo "  LD   $@"
	@$(CXX) $(LDFLAGS) $(OBJS) $(LDLIBS) -o $@

$(BIN): $(ELF)
	@$(OBJCOPY) -O binary $< $@

$(HEX): $(ELF)
	@$(OBJCOPY) -O ihex $< $@

size: $(ELF)
	@$(SIZE) $<

# Drag-and-drop programming through the ST-LINK mass-storage drive.
NUCLEO_DRIVE ?= $(firstword $(wildcard /Volumes/NOD_H7* /media/*/NOD_H7* /run/media/*/NOD_H7*))
flash: $(BIN)
ifeq ($(NUCLEO_DRIVE),)
	$(error Nucleo USB drive not found. Plug in the board or pass NUCLEO_DRIVE=/path/to/drive)
endif
	cp $(BIN) "$(NUCLEO_DRIVE)/"
	@echo "Copied to $(NUCLEO_DRIVE). The ST-LINK LED blinks while programming; the board then resets."

print-sources:
	@echo $(TFLM_CORE_SRCS) $(TFLM_KERNEL_SRCS) | tr ' ' '\n'

clean:
	rm -rf $(BUILD_DIR)

-include $(OBJS:.o=.d)
