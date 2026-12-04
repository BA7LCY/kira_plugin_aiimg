"""只用合成服务商验证关闭、取消与日志边界。"""

import asyncio
import unittest
from pathlib import Path
from unittest.mock import AsyncMock
from types import SimpleNamespace

from core.provider_registry import ProviderRegistry, logger


class ProviderCloseTests(unittest.IsolatedAsyncioTestCase):
    async def test_shared_close_failure_is_debug_only_and_does_not_stop_other_backends(self):
        registry = ProviderRegistry({}, data_dir=Path("."))
        detail = "synthetic private connection text"
        shared = SimpleNamespace(close=AsyncMock(side_effect=OSError(detail)))
        healthy = SimpleNamespace(close=AsyncMock())
        registry._image_backends = {"shared": shared, "healthy": healthy}
        registry._video_backends = {"shared": shared}

        with self.assertLogs(logger, level="DEBUG") as captured:
            await registry.close()

        shared.close.assert_awaited_once()
        healthy.close.assert_awaited_once()
        self.assertFalse(registry._image_backends or registry._video_backends)
        self.assertEqual([row.levelname for row in captured.records], ["DEBUG"])
        self.assertIn("OSError", captured.output[0])
        self.assertNotIn(detail, captured.output[0])

    async def test_cancelled_close_remains_available_for_the_next_close(self):
        registry = ProviderRegistry({}, data_dir=Path("."))
        shared = SimpleNamespace(close=AsyncMock(side_effect=[asyncio.CancelledError(), None]))
        registry._image_backends = {"shared": shared}
        registry._video_backends = {"shared": shared}
        with self.assertRaises(asyncio.CancelledError):
            await registry.close()
        self.assertIs(registry._image_backends["shared"], shared)
        self.assertIs(registry._video_backends["shared"], shared)
        await registry.close()
        self.assertFalse(registry._image_backends or registry._video_backends)
        self.assertEqual(shared.close.await_count, 2)
