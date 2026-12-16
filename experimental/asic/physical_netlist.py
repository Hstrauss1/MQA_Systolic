"""Remove unused structural X aliases that OpenSTA imports as a GROUND net."""
import hashlib
import re
import sys
from collections import Counter

from native_inputs import OUT, CASES


def strip_dead_aliases(text):
    # Yosys escapes hierarchical names. A reference to this exact name
    # anywhere (including a pin, concatenation or slice) forbids deletion.
    aliases = re.compile(r"(?m)^  assign (\\\S+)\s+(?:\[\d+(?::\d+)?\]\s+)?= (\d+)'b(x+);[ \t]*\n")
    declarations = set(re.findall(r"(?m)^  wire (?:\[\d+:\d+\] )?(\\\S+) +;$", text))
    references = Counter(re.findall(r'\\\S+', text))
    def remove(match):
        name, width, bits = match.groups()
        if name not in declarations or references[name] != 2 or int(width) != len(bits):
            raise ValueError('Cannot demonstrate an unused X alias: '+name)
        return ''
    result, count = aliases.subn(remove, text)
    if re.search(r"\d+'[bB][01xX]*[xX]", result):
        raise ValueError('Additional unresolved bits in mapped Verilog')
    return result, count


if __name__ == '__main__':
    for name in sys.argv[1:]:
        assert name in CASES
        data = (OUT/(name+'.v')).read_text()
        clean, count = strip_dead_aliases(data)
        dest = OUT/(name+'-physical.v')
        dest.write_text(clean, newline='\n')
        print(name, 'dropped unused X aliases', count, 'physical SHA256',
              hashlib.sha256(dest.read_bytes()).hexdigest())
