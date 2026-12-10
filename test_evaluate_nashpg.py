from contextlib import redirect_stdout
from io import StringIO
import tempfile
import unittest
from pathlib import Path
import torch
from tournament_models import TeamModel
from evaluate_nashpg import run_round_robin, stack_bin


class RoundRobinTests(unittest.TestCase):
    def test_stack_boundaries(self):
        self.assertEqual([stack_bin(x) for x in [0,5,15,30,100]],
                         ['0-5','5-15','15-30','30-100','100+'])

    def test_all_pairs(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            run=root/'models'
            for mode in 'ABCD':
                d=run/mode
                d.mkdir(parents=True)
                torch.save(dict(mode=mode,model=TeamModel(mode).state_dict()),d/'final.pt')
            out=root/'eval'
            output=StringIO()
            with redirect_stdout(output):
                results=run_round_robin(run,out,2,3000000000,5,10,5)
            lines=output.getvalue().splitlines()
            self.assertEqual(len(lines),6)
            for line, result in zip(lines, results):
                self.assertIn(f"({result['model_a']} win {result['win_a']:.3f})", line)
            self.assertEqual(len(results),6)
            for r in results:
                self.assertEqual(r['wins_a']+r['wins_b']+r['unresolved'],2)
                self.assertLessEqual(r['ci_a_low'],r['win_a'])
                self.assertGreaterEqual(r['ci_a_high'],r['win_a'])
            for name in ('config.json','matches.csv','summary.csv','behavior.csv'):
                self.assertTrue((out/name).exists())


if __name__=='__main__':
    unittest.main()
