"""Independent slot-level sanity checks for direct banking and energy accounting."""
import unittest

from direct_banks import counts,brute,groups


class DirectChecks(unittest.TestCase):
    def test_rtl_geometry(self):
        c=counts(8,4)
        self.assertEqual((c['naive_conflicts'],c['shadow_tokens'],c['direct_keys']),(0,0,30))
        self.assertEqual(c['direct_keys']*64,1920)
        self.assertEqual(c['injected_keys']*64,768)

    def test_collision_and_shadow(self):
        for c in range(2,15):
            for n in range(1,9*c+1):
                x=counts(n,c)
                self.assertEqual(brute(n,c),(x['naive_conflicts'],x['shadow_tokens'],x['direct_keys']))
                self.assertLessEqual(x['shadow_tokens'],c-2)

    def test_wide_edges(self):
        for c in (216,354):
            for n in (c,2*c,2*c+1,3*c-2,3*c,4*c):
                self.assertEqual(groups(n,c)[-1][1],n)
                x=counts(n,c)
                self.assertEqual(brute(n,c),(x['naive_conflicts'],x['shadow_tokens'],x['direct_keys']))
            self.assertEqual(counts(3*c-2,c)['shadow_tokens'],c-2)
            self.assertEqual(counts(4*c,c)['shadow_tokens'],0)


if __name__=='__main__':
    unittest.main()
