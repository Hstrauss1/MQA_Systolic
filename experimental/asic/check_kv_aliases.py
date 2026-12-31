"""Regression for dead X aliases on mapped shift-register vectors."""
import unittest
from physical_netlist import strip_dead_aliases


class MappedAliases(unittest.TestCase):
    name = r'\head[1].right.fast.upper.pipe'
    decl = f'  wire [2:0] {name} ;\n'
    alias = f"  assign {name} [2] = 1'bx;\n"

    def test_dead_stage_only(self):
        live = self.decl+f'    .A({self.name} [0]),\n    .Q({self.name} [1]),\n'
        self.assertEqual(strip_dead_aliases(live+self.alias),(live,1))

    def test_ambiguous_or_used(self):
        n = self.name
        for use in (n+' [2]', n+' [02]', n+' [1:0]', n+' [idx]', n+' ',
                    '{other, '+n+' [2]}', n+' [2:0]'):
            with self.subTest(use=use), self.assertRaises(ValueError):
                strip_dead_aliases(self.decl+self.alias+f'    .A({use}),\n')

    def test_malformed(self):
        for text in (self.alias, self.decl+self.alias*2,
                     self.decl+self.alias.replace("1'bx", "2'bxx"),
                     self.decl+self.alias.replace("1'bx", "2'b0x")):
            with self.subTest(text=text), self.assertRaises(ValueError):
                strip_dead_aliases(text)


if __name__ == '__main__':
    unittest.main()
