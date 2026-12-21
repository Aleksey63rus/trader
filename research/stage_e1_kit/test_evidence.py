from datetime import date
from dataclasses import replace
import unittest
from evidence import Group, Episode, historical_counts, frequency_for_screen, validation_summary, compare_decisions
G=Group('DEMO','E3','r1','policy1','D','primary','impulse','3','up','near','far','strict')
T=date(2026,4,1)
R=Episode('a',G,date(2026,2,1),date(2026,3,2),date(2026,2,20),'target_first')

class Checks(unittest.TestCase):
    def test_outcomes(self):
        items=[R,R,replace(R,key='b',outcome='ambiguous'),replace(R,key='c',outcome='expired',known_at=R.horizon_end),
               replace(R,key='d',outcome='invalidated'),replace(R,key='p',outcome='pending'),replace(R,key='t',outcome='no_target')]
        x=historical_counts(items,G,T)
        self.assertEqual((x['n'],x['hits'],x['frequency'],x['if_all_ambiguous_hit']),(4,1,.25,.5))
    def test_dedup(self):
        with self.assertRaises(ValueError):
            historical_counts([R,replace(R,outcome='expired',known_at=R.horizon_end)],G,T)
    def test_no_future(self):
        late=date(2026,4,2)
        rows=[replace(R,horizon_end=late),replace(R,known_at=late),replace(R,horizon_end=None)]
        self.assertIsNone(historical_counts(rows,G,T)['frequency'])
        self.assertEqual(historical_counts(rows+[R],G,T),historical_counts([R],G,T))
    def test_group(self):
        for k in ['symbol','policy','experiment','role','pattern','target_band','cancel_band','wave','rules']:
            self.assertEqual(historical_counts([R],replace(G,**{k:'other'}),T)['n'],0)
    def test_dates(self):
        with self.assertRaises(ValueError):
            historical_counts([replace(R,known_at=R.issued)],G,T)
    def test_validation(self):
        x=validation_summary([('a',.75,.5,'target_first'),('b',.25,.5,'expired')])
        self.assertEqual(x['brier'],.0625)
        self.assertEqual(x['base_brier'],.25)
        self.assertEqual(x['calibration'][0]['observed'],0.)
        self.assertIsNone(validation_summary([])['brier'])
        with self.assertRaises(ValueError):
            validation_summary([('a',.75,.5,'pending')])
    def test_screen(self):
        panel=dict(symbol='DEMO',snapshot='fixture',asOf=T.isoformat(),demo=False,horizon=20)
        scenario=dict(key='event',target=105,cancel=95,direction='up',boundary='strict',status='active')
        x=frequency_for_screen([R],G,panel,scenario)
        self.assertEqual(x['state'],'frequency')
        self.assertNotIn('p',x)
        self.assertIsNone(frequency_for_screen([],G,panel,scenario))
    def test_selection(self):
        r=compare_decisions({1:('a','1'),2:('b','2'),3:('p','3')},{1:('b','1'),2:('b','3'),4:('r','4')})
        self.assertEqual((r['common_dates'],r['left_only'],r['right_only'],r['changed_models'],r['changed_events']),(2,[3],[4],[1],[2]))
if __name__ == '__main__':
    unittest.main()
