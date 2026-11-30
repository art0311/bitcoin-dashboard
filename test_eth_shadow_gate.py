"""Offline safety checks for the opt-in ETH shadow recording gate.

No network calls or database credentials required.
"""
import os
import sys
import types
import unittest
from unittest.mock import patch
from asset_config import get_asset

# Tests inspect the configuration gate only; avoid needing Yahoo Finance locally.
try:
    import yfinance  # noqa: F401
except ImportError:
    sys.modules["yfinance"] = types.ModuleType("yfinance")

from directional_score_job import checked_asset


class ShadowGateTests(unittest.TestCase):
    def test_eth_write_still_blocked_by_default(self):
        with patch.dict(os.environ, {'ETH_SHADOW_RECORDING': '0'}):
            with self.assertRaises(ValueError):
                checked_asset('ETH', save=True)

    def test_eth_write_allowed_only_with_explicit_opt_in(self):
        with patch.dict(os.environ, {'ETH_SHADOW_RECORDING': '1'}):
            self.assertEqual(checked_asset('ETH', save=True).symbol, 'ETH')

    def test_btc_write_unchanged(self):
        with patch.dict(os.environ, {'ETH_SHADOW_RECORDING': '0'}):
            self.assertEqual(checked_asset('BTC', save=True).symbol, 'BTC')

    def test_eth_flag_remains_disabled_in_registry(self):
        self.assertFalse(get_asset('ETH').directional_tracking_enabled)

    def test_unknown_asset_never_allowed(self):
        with patch.dict(os.environ, {'ETH_SHADOW_RECORDING': '1'}):
            with self.assertRaises(ValueError):
                checked_asset('SOL', save=True)


if __name__ == '__main__':
    unittest.main()
