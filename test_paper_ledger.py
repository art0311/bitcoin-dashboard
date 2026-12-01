"""Offline tests for the client-side read-only default and RPC interface."""
import os
import unittest
from unittest.mock import patch
from datetime import datetime, timezone
from trading_engine import Decision, D
import paper_ledger_client as ledger

class LedgerClientTests(unittest.TestCase):
    def setUp(self):
        self.decision = Decision('test-id','BTC','BUY',D('100'),
              datetime.now(timezone.utc).isoformat(),'test-v1','Test only')
        self.marks={'BTC': D('60000'),'ETH':D('1800')}
        self.ts=datetime.now(timezone.utc).isoformat()

    def test_virtual_writes_off_by_default(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(ledger,'_request') as req:
            with self.assertRaises(ledger.LedgerError):
                ledger.apply_virtual_decision(self.decision,self.marks,self.ts)
            req.assert_not_called()

    def test_explicit_flag_calls_only_paper_rpc(self):
        with patch.dict(os.environ, {'PAPER_LEDGER_WRITES':'1'}), patch.object(ledger,'_request',return_value={'status':'FILLED'}) as req:
            result=ledger.apply_virtual_decision(self.decision,self.marks,self.ts)
            self.assertEqual(result['status'],'FILLED')
            args=req.call_args.args
            self.assertEqual(args[0], 'POST')
            self.assertEqual(args[1], '/rest/v1/rpc/paper_apply_decision')
            self.assertEqual(args[2]['p_decision']['asset'],'BTC')
            self.assertEqual(args[2]['p_decision']['notional_usd'],'100')

    def test_portfolio_reads_only(self):
        with patch.object(ledger,'_request',return_value=[]) as req:
            ledger.get_portfolio()
            self.assertEqual(req.call_args.args[0],'GET')
            self.assertIn('paper_portfolios',req.call_args.args[1])

    def test_read_positions_and_events(self):
        with patch.object(ledger,'_request',return_value=[]) as req:
            ledger.get_positions('fake')
            self.assertEqual(req.call_args.args[0],'GET')
            ledger.get_events('fake')
            self.assertEqual(req.call_args.args[0],'GET')

    def test_no_alpaca_import_or_order(self):
        import inspect
        src=inspect.getsource(ledger)
        self.assertNotIn('alpaca-py',src)
        self.assertNotIn('paper-api.alpaca.markets',src)
        self.assertNotIn('/v2/orders',src)

if __name__=='__main__': unittest.main()
