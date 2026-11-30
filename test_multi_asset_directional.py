"""Offline tests: no API calls, no Supabase credentials or writes.

Run with: python -m unittest -v test_multi_asset_directional.py
"""
import os
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

import pandas as pd

import directional_score_job as job
import directional_score_storage as storage
from asset_config import get_asset


class StorageIsolationTests(unittest.TestCase):
    def test_pending_queries_explicitly_filter_asset(self):
        for symbol in ('BTC', 'ETH'):
            with self.subTest(symbol=symbol), patch.object(storage, 'request', return_value=[]) as req:
                storage.due_snapshots(asset=symbol)
                self.assertEqual(req.call_args.kwargs['filters']['asset'], 'eq.' + symbol)
                self.assertEqual(req.call_args.kwargs['filters']['status'], 'eq.pending')

    def test_updates_require_matching_asset(self):
        with patch.object(storage, 'request', return_value=[]) as req:
            storage.record_actual(123, 2000, '2026-11-30T00:00:00+00:00',
                                  '2026-11-30T00:00:01+00:00', asset='ETH')
            filters = req.call_args.kwargs['filters']
            self.assertEqual(filters['asset'], 'eq.ETH')
            self.assertEqual(filters['id'], 'eq.123')
            self.assertEqual(filters['status'], 'eq.pending')

    def test_duplicate_conflict_key_includes_asset(self):
        with patch.object(storage, 'request', return_value=[{'id': 1}]) as req:
            storage.insert_snapshot({'asset': 'ETH'})
            self.assertEqual(req.call_args.kwargs['filters']['on_conflict'],
                             'asset,model_version,sample_bucket')

    def test_asset_is_mandatory_and_unknown_rejected(self):
        with self.assertRaises(TypeError):
            storage.due_snapshots()
        with self.assertRaises(ValueError):
            storage.due_snapshots(asset='SOL')


class JobIsolationTests(unittest.TestCase):
    def test_eth_writes_blocked_without_shadow_opt_in(self):
        # Production default: an ETH save must fail without explicit authorization.
        with patch.dict(os.environ, {'ETH_SHADOW_RECORDING': '0'}):
            with self.assertRaises(ValueError):
                job.checked_asset('ETH', save=True)
            self.assertEqual(job.checked_asset('ETH', save=False).symbol, 'ETH')
            self.assertEqual(job.checked_asset('BTC', save=True).symbol, 'BTC')

    def test_eth_capture_preview_mocks_all_external_sources(self):
        price_time = datetime.now(timezone.utc)
        daily = pd.Series([1500 + i * 5 for i in range(35)],
                          index=pd.date_range('2026-10-25', periods=35, tz='UTC'))
        outlook = {'ready': True, 'up_score': 31, 'down_score': 69,
                   'direction': 'Bearish lean', 'coverage': .85,
                   'components': [{'name': 'Price momentum', 'weight': .35,
                                   'signal': -.2, 'detail': 'fixture'}]}
        zones = {'valid': True, 'price': 1600.0, 'asof': price_time.isoformat(),
                 'version': 'fixture', 'long': {'price': 1500}, 'short': {'price': 1700}}
        etf = [('2026-11-20', -12.0)]
        context = {'available': 3, 'contract': 'ETHUSDT.6'}
        with patch.dict(os.environ, {'COINALYZE_API_KEY': 'test-only'}), \
             patch.object(job, 'validated_live_price', return_value=(1600.0, price_time)), \
             patch.object(job, 'prices', return_value=daily), \
             patch.object(job, 'fetch_asset_derivatives', return_value=context), \
             patch.object(job, 'fetch_modeled_liquidation_zones', return_value=zones) as zone_call, \
             patch.object(job, 'fetch_asset_etf_history', return_value=(etf, {'source': 'ETH fixture', 'fresh': True})), \
             patch.object(job, 'compute_directional_outlook', return_value=outlook) as scorer, \
             patch.object(job, 'insert_snapshot') as write:
            job.capture(get_asset('ETH'), save=False)
            zone_call.assert_called_once_with('ETH')
            self.assertIs(scorer.call_args.args[1], zones)
            self.assertEqual(scorer.call_args.args[3], etf)
            write.assert_not_called()

    def test_evaluation_uses_eth_only_and_matching_prices(self):
        target = datetime(2026, 11, 29, 12, 2, tzinfo=timezone.utc)
        hist = pd.Series([1600.0, 1660.0, 1700.0],
                         index=pd.date_range('2026-11-29T12:00:00Z', periods=3, freq='5min'))
        rows = [{'id': 17, 'asset': 'ETH', 'target_at': target.isoformat(),
                 'starting_price': 1500, 'direction': 'Bullish lean'},
                # Defensive guard: even if the DB accidentally returned BTC, don't evaluate it.
                {'id': 18, 'asset': 'BTC', 'target_at': target.isoformat(),
                 'starting_price': 50000, 'direction': 'Bearish lean'}]
        with patch.object(job, 'due_snapshots', return_value=rows) as due, \
             patch.object(job, 'prices', return_value=hist) as prices, \
             patch.object(job, 'record_actual') as write:
            job.evaluate(get_asset('ETH'), save=False)
            due.assert_called_once_with(asset='ETH')
            prices.assert_called_once_with('5m', '30d', get_asset('ETH'))
            write.assert_not_called()

    def test_eth_evaluation_cannot_save_without_shadow_opt_in(self):
        # Evaluation writes are also forbidden when the ETH shadow gate is off.
        with patch.dict(os.environ, {'ETH_SHADOW_RECORDING': '0'}), \
             patch.object(job, 'due_snapshots') as due:
            with self.assertRaises(ValueError):
                job.evaluate(get_asset('ETH'), save=True)
            due.assert_not_called()


if __name__ == '__main__':
    unittest.main()
