"""Find a local Blender installation without importing graphics libraries."""

import os
import shutil


def blender():
    custom = os.getenv("BLENDER")
    if custom:
        return shutil.which(custom)
    return shutil.which("blender") or shutil.which(
        "/Applications/Blender.app/Contents/MacOS/Blender"
    )


def available():
    return blender() is not None
