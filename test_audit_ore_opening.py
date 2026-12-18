import unittest

from audit_ore_opening import AuditRace, explain, qualifying_pair, snapshot


class OpeningAuditTests(unittest.TestCase):
    def test_large_lead_requires_both_ratio_and_absolute_threshold(self):
        self.assertIsNone(qualifying_pair((11,0,0,0)))
        self.assertIsNone(qualifying_pair((32,26,3,2)))
        self.assertEqual(qualifying_pair((15,10,3,2)),None)  # only five ahead
        self.assertEqual(qualifying_pair((18,12,3,2)),(0,1))

    def test_signed_birth_and_loss_terms_explain_the_whole_gap(self):
        opening=dict(second=15,army=(20,10,5,3),ore=(22,12,5,3),
                     special=(0,1,0,0),combat=(2,3,0,0),other=(0,0,0,0))
        self.assertEqual(explain(opening,(0,1))["contributions"],
                         {"ore":10,"combat":1,"special":-1,"other":0})
        self.assertEqual(explain(opening,(0,1))["kind"],"ore")
        opening.update(ore=(22,20,5,3),special=(0,0,0,0),combat=(2,10,0,0))
        self.assertEqual(explain(opening,(0,1))["kind"],"combat")

    def test_live_delivery_and_recorded_combat_reconcile_with_headcounts(self):
        race=AuditRace(12017002)
        race.tick=60
        workers={i:next(a for a in race.ants if a.colony["id"]==i) for i in range(2)}
        for i,worker in workers.items():
            worker.cargo=True
            self.assertTrue(race._deliver(worker,i))
        attacker,victim=race.ants[-2:]
        race._record_defeat(attacker,victim)
        race.ants.remove(victim)
        race._record_defeat(attacker,workers[1])
        race.ants.remove(workers[1])
        now=snapshot(race)
        self.assertEqual(now["army"],(1,0,0,0))
        self.assertEqual(now["ore"],(1,1,0,0))
        self.assertEqual(now["combat"],(0,1,0,0))
        self.assertEqual(now["worker_combat"],(0,1,0,0))
        self.assertEqual(now["other"],(0,0,0,0))
        self.assertEqual(now["special"],(0,0,0,0))
