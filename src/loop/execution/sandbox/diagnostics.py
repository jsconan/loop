"""Recognize permission failure text in native command output."""

import re

PERMISSION_FAILURE = re.compile(
    r"\b(?:permission denied|operation not permitted|read-only file system)\b",
    re.IGNORECASE,
)
