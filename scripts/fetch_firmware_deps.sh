#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# fetch_firmware_deps.sh
#
# Downloads (git clone only, nothing is executed) the third-party sources the
# STM32H753 firmware needs into firmware/third_party/ :
#
#   stm32h7xx_hal_driver/  STM32H7 HAL                    (ST, BSD-3)
#   cmsis_device_h7/       CMSIS device headers+startup   (ST, Apache-2.0)
#   cmsis_core/Include/    CMSIS-6 Cortex-M core headers  (Arm, Apache-2.0)
#   tflite_micro/          TensorFlow Lite for Microcontrollers (Apache-2.0)
#   cmsis_nn/              CMSIS-NN optimized int8 kernels, at the commit
#                          pinned by TFLM                 (Arm, Apache-2.0)
#   flatbuffers/include/   FlatBuffers headers, version pinned by TFLM
#
# Usage:  ./scripts/fetch_firmware_deps.sh        (safe to re-run)
# -----------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THIRD_PARTY_DIR="${REPO_ROOT}/firmware/third_party"

HAL_DRIVER_TAG="v1.11.5"
CMSIS_DEVICE_TAG="v1.10.6"
CMSIS_CORE_TAG="v6.1.0"
FLATBUFFERS_TAG="v25.9.23"                                   # see TFLM download_dependencies.py
CMSIS_NN_COMMIT="ece8aa0df4bee4fc928c294e18059071649c88bb"   # see TFLM ext_libs/cmsis_nn_download.sh

mkdir -p "${THIRD_PARTY_DIR}"
cd "${THIRD_PARTY_DIR}"

clone_tag() {   # <url> <tag|branch> <dest>
  local url="$1" ref="$2" dest="$3"
  if [[ -d "${dest}" ]]; then echo "[skip]  ${dest}"; return; fi
  echo "[fetch] ${url} @ ${ref}"
  git -c advice.detachedHead=false clone --quiet --depth 1 --branch "${ref}" "${url}" "${dest}"
  rm -rf "${dest}/.git"
}

clone_commit() { # <url> <sha> <dest>
  local url="$1" sha="$2" dest="$3"
  if [[ -d "${dest}" ]]; then echo "[skip]  ${dest}"; return; fi
  echo "[fetch] ${url} @ ${sha:0:12}"
  mkdir -p "${dest}" && git -C "${dest}" init --quiet
  git -C "${dest}" fetch --quiet --depth 1 "${url}" "${sha}"
  git -C "${dest}" -c advice.detachedHead=false checkout --quiet FETCH_HEAD
  rm -rf "${dest}/.git"
}

clone_tag https://github.com/STMicroelectronics/stm32h7xx-hal-driver.git "${HAL_DRIVER_TAG}" stm32h7xx_hal_driver
clone_tag https://github.com/STMicroelectronics/cmsis-device-h7.git      "${CMSIS_DEVICE_TAG}" cmsis_device_h7
clone_tag https://github.com/tensorflow/tflite-micro.git                 main                  tflite_micro
clone_commit https://github.com/ARM-software/CMSIS-NN.git                "${CMSIS_NN_COMMIT}"  cmsis_nn

if [[ ! -d cmsis_core ]]; then
  clone_tag https://github.com/ARM-software/CMSIS_6.git "${CMSIS_CORE_TAG}" _cmsis6
  mkdir -p cmsis_core && cp -R _cmsis6/CMSIS/Core/Include cmsis_core/ && cp _cmsis6/LICENSE cmsis_core/
  rm -rf _cmsis6
fi

if [[ ! -d flatbuffers ]]; then
  clone_tag https://github.com/google/flatbuffers.git "${FLATBUFFERS_TAG}" _flatbuffers
  mkdir -p flatbuffers && cp -R _flatbuffers/include flatbuffers/ && cp _flatbuffers/LICENSE flatbuffers/
  rm -rf _flatbuffers
fi

echo "Done. Third-party sources are in: ${THIRD_PARTY_DIR}"
