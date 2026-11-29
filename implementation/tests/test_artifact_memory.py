import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import psutil
from implementation.artifact_memory import snapshot


class ArtifactMemoryTests(unittest.TestCase):
    def test_native_children_count_even_without_private_page_permission(self):
        child = Mock(pid=2)
        child.memory_info.return_value = SimpleNamespace(rss=200)
        child.memory_full_info.side_effect = psutil.AccessDenied(2)
        root = Mock(pid=1)
        root.children.return_value = [child]
        root.memory_info.return_value = SimpleNamespace(rss=100)
        root.memory_full_info.return_value = SimpleNamespace(uss=80, pss=90)
        with patch('implementation.artifact_memory.psutil.Process', return_value=root):
            result = snapshot()
        self.assertEqual(result['summed_rss_bytes'], 300)
        self.assertEqual(len(result['processes']), 2)
        self.assertNotIn('summed_pss_bytes', result)

    def test_shared_page_metric_is_reported_separately(self):
        root = Mock(pid=1)
        root.children.return_value = []
        root.memory_info.return_value = SimpleNamespace(rss=100)
        root.memory_full_info.return_value = SimpleNamespace(uss=70, pss=80)
        with patch('implementation.artifact_memory.psutil.Process', return_value=root):
            result = snapshot()
        self.assertEqual(result['summed_rss_bytes'], 100)
        self.assertEqual(result['summed_uss_bytes'], 70)
        self.assertEqual(result['summed_pss_bytes'], 80)
