"""Shared pytest fixtures: builds the PC version of the firmware logic once per session."""
from __future__ import annotations

import ctypes
import platform
import subprocess
from pathlib import Path

import pytest

SIM_DIR = Path(__file__).parent / "firmware_sim"
LIB_EXT = "dylib" if platform.system() == "Darwin" else "so"


@pytest.fixture(scope="session")
def firmware_sim_build() -> Path:
    result = subprocess.run(["make", "-C", str(SIM_DIR), "-j8"], capture_output=True, text=True)
    if result.returncode != 0:
        pytest.fail(f"building tests/firmware_sim failed:\n{result.stdout}\n{result.stderr}")
    return SIM_DIR / "build"


@pytest.fixture(scope="session")
def firmware_logic(firmware_sim_build: Path) -> ctypes.CDLL:
    return ctypes.CDLL(str(firmware_sim_build / f"libfirmware_logic.{LIB_EXT}"))
