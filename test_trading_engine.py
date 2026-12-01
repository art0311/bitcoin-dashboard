import unittest
from datetime import datetime, timezone, timedelta
from decimal import Decimal as D
from trading_engine import PaperEngine, Limits, Decision

NOW=datetime.now(timezone.utc)
SIGNAL=(NOW-timedelta(minutes=1)).isoformat()
QUOTE=NOW.isoformat()
MARKS={'BTC':D('60000'),'ETH':D('1800')}

def decision(i, asset='BTC', action='BUY', amount='500', signal=SIGNAL):
    return Decision(str(i),asset,action,D(amount),signal,'test-v1','test')

class PaperTradingTests(unittest.TestCase):
    def setUp(self): self.engine=PaperEngine()
    def run_dec(self,i,asset='BTC',action='BUY',amount='500',marks=MARKS,quote=QUOTE,signal=SIGNAL):
        return self.engine.process(decision(i,asset,action,amount,signal),marks,quote)
    def test_buy_cash_debits_exact_budget_and_fee(self):
        r=self.run_dec('a')
        self.assertEqual(r['status'],'FILLED')
        self.assertEqual(self.engine.cash,D('9500'))
        self.assertGreater(D(r['fee_usd']),0)
    def test_hold_creates_event_no_trade(self):
        self.assertEqual(self.run_dec('a',action='HOLD',amount='0')['status'],'HELD')
        self.assertEqual(self.engine.cash,D('10000'))
    def test_sell_owned_only(self):
        self.assertEqual(self.run_dec('a',action='SELL')['status'],'REJECTED')
        self.run_dec('b')
        self.assertEqual(self.run_dec('c',action='SELL')['status'],'FILLED')
        self.assertEqual(self.engine.units['BTC'],D('0'))
    def test_duplicate_request_no_double_fill(self):
        self.run_dec('a')
        self.assertEqual(self.run_dec('a')['status'],'FILLED')
        self.assertEqual(len(self.engine.ledger),1)
        self.assertEqual(self.engine.cash,D('9500'))
    def test_per_order_limit(self):
        self.assertIn('per-order',self.run_dec('a',amount='1001')['detail'])
    def test_single_asset_cap(self):
        for i in range(2):self.assertEqual(self.run_dec(str(i),amount='900')['status'],'FILLED')
        self.assertEqual(self.run_dec('third',amount='900')['status'],'REJECTED')
    def test_total_exposure_cap(self):
        for i in range(2):self.run_dec(f'b{i}',amount='1000')
        for i in range(2):self.run_dec(f'e{i}',asset='ETH',amount='1000')
        self.assertEqual(self.run_dec('b3',amount='1000')['status'],'REJECTED')
    def test_no_leverage(self):
        self.engine.cash=D('1')
        self.assertIn('insufficient cash',self.run_dec('a')['detail'])
    def test_no_future_quote_leakage(self):
        future=(NOW+timedelta(hours=1)).isoformat()
        self.assertEqual(self.run_dec('a',signal=future)['status'],'REJECTED')
    def test_no_short_and_unsupported_asset(self):
        self.assertEqual(self.run_dec('a','SOL')['status'],'REJECTED')
        self.assertEqual(self.run_dec('b',action='SELL')['status'],'REJECTED')
    def test_invalid_or_missing_quote(self):
        self.assertEqual(self.run_dec('a',marks={'BTC':D('0'),'ETH':D('1800')})['status'],'REJECTED')
    def test_daily_loss_kill_switch(self):
        self.engine.day=NOW.date().isoformat()
        self.engine.day_start_equity=D('11000')
        self.assertIn('halted',self.run_dec('a')['detail'])
        self.assertTrue(self.engine.halted)
        self.assertEqual(self.run_dec('b')['status'],'REJECTED')
    def test_no_broker_or_db_dependencies(self):
        import sys
        self.assertNotIn('alpaca_trade_api',sys.modules)
        self.assertNotIn('alpaca',sys.modules)
        self.assertNotIn('supabase',sys.modules)
    def test_fee_slippage_reduce_initial_nav(self):
        self.run_dec('a')
        self.assertLess(self.engine.equity(MARKS),D('10000'))

if __name__=='__main__':unittest.main(verbosity=2)
