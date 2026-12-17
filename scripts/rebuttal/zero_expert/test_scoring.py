import unittest

if __package__:
    from . import scoring as s
else:
    import scoring as s


def prediction(answer, value):
    return {'answer':answer, 'wups':value, 'exact_match':value == 1}


def rows(split):
    for task in s.TASKS:
        for g in s.FOLDS:
            if split == 'val' and g == 'G0':
                continue
            for i in range(4 if g == 'G4' else 1):
                # G4 deliberately has more examples: equal group weights are wrong.
                mix = prediction('mixed', float(task != 'DB' or g != 'G4'))
                base = prediction('base', 1.)
                pred = {m:mix for m in ('mix','top1','cal','soft')}
                pred.update(base=base, oracle=base)
                for gamma in s.GAMMAS:
                    pred[s.soft_key(gamma)] = base if gamma == 1. else mix
                yield dict(bank='qv', fold='G0', split=split, task=task, group=g,
                           panel='novel' if g == 'G0' else 'seen', question_id=f'{task}/{g}/{i}',
                           entropy=.7, routing_correct=True, predictions=pred)


class NativePanelTests(unittest.TestCase):
    def test_lock_uses_strict_threshold_and_ties_toward_less_shrinkage(self):
        lock = s.select(rows('val'))
        self.assertEqual((lock['tau'], lock['gamma']), (.5, 1.))
        equal = next(v for v in lock['hard_grid'] if v['tau'] == .7)
        self.assertEqual(equal['DB'], 42.86)
        self.assertIsNone(equal['entropy_diagnostics']['DB']['high_entropy_base_minus_mix_pp'])
        self.assertAlmostEqual(lock['hard_grid'][0]['entropy_diagnostics']['DB']['high_entropy_base_minus_mix_pp'], 400/7)

    def test_test_labels_never_enter_selection(self):
        with self.assertRaises(ValueError):
            s.select(rows('test'))
        val = list(rows('val'))
        with self.assertRaises(ValueError):
            s.select(val + [val[0]])
        with self.assertRaises(ValueError):
            s.select(val[1:])

    def test_db_gain_affects_ap7_not_ap6(self):
        lock = s.select(rows('val'))
        report = s.summarize((s.apply_hard(r,lock['tau']) for r in rows('test')), lock)
        self.assertEqual(report['scores']['seen']['mix']['DB_EM'], 42.86)
        gains = report['gaps']['seen']['hard_gain']
        self.assertAlmostEqual(gains['AP7'], (100-42.86)/7)
        self.assertEqual(gains['AP6'], 0.)
        self.assertEqual(report['gaps']['novel']['hard_gain']['DB'], 0.)
        r = next(rows('test')); s.apply_hard(r, .7)
        self.assertEqual(r['predictions']['hard']['answer'], 'mixed')


if __name__ == '__main__':
    unittest.main()
