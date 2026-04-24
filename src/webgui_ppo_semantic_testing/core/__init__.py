"""Core browser execution modules."""

from .webdriver_manager import BrowserSessionError, WebDriverManager, WebDriverSessionHandle
from .waits import wait_for_document_ready

__all__ = [
    "BrowserSessionError",
    "WebDriverManager",
    "WebDriverSessionHandle",
    "wait_for_document_ready",
]
