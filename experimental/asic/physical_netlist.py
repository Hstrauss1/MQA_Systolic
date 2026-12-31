"""Remove unused structural X aliases that OpenSTA imports as a GROUND net."""
import hashlib
import re
import sys
from collections import Counter

from native_inputs import OUT, CASES, FEEDBACK


def strip_dead_aliases(text):
    # Yosys escapes hierarchical names. A reference to a candidate dead
    # bit anywhere (including a pin, concatenation or slice) forbids deletion.
    aliases = re.compile(r"(?m)^  assign (\\\S+)\s+(?:\[(\d+)(?::(\d+))?\]\s+)?= (\d+)'b(x+);[ \t]*\n")
    declarations = set(re.findall(r"(?m)^  wire (?:\[\d+:\d+\] )?(\\\S+) +;$", text))
    references = Counter(re.findall(r'\\\S+', text))
    def remove(match):
        name, hi, lo, width, bits = match.groups()
        if name not in declarations or int(width) != len(bits):
            raise ValueError('Cannot demonstrate an unused X alias: '+name)
        if hi is not None and int(hi)-int(lo or hi)+1 != int(width):
            raise ValueError('Mismatched slice width: '+name)
        if references[name] != 2:
            # Merged valid pipelines can leave a single unused stage in
            # a live bus. Accept only provably disjoint constant selects.
            if hi is None:
                raise ValueError('Live X alias: '+name)
            high, low = int(hi), int(lo or hi)
            decl = re.compile(r'(?m)^  wire \[(\d+):(\d+)\] '+re.escape(name)+r' +;$')
            bounds = decl.findall(text)
            if len(bounds) != 1 or not int(bounds[0][1]) <= low <= high <= int(bounds[0][0]):
                raise ValueError('Ambiguous X alias bounds: '+name)
            # Skip only this precise assignment and its declaration.
            definition = match.start(1)
            declaration = text.index(name, decl.search(text).start())
            uses = list(re.finditer(re.escape(name)+r'(?=\s|$)', text))
            if len(uses) != references[name]:
                raise ValueError('Inconsistent alias references: '+name)
            bit_select = re.compile(r'\s+\[(\d+)\]')
            for use in uses:
                if use.start() in (declaration, definition):
                    continue
                sel = bit_select.match(text, use.end())
                if not sel or low <= int(sel[1]) <= high:
                    raise ValueError('X drives a potentially used vector bit: '+name)
        return ''
    result, count = aliases.subn(remove, text)
    # The swapping controller also has unused bits of ordinary vector
    # names. Only drop such a bit when every other use is a different,
    # constant bit-select. A slice, port connection or full use fails shut.
    plain = re.compile(r"(?m)^  assign (\w+)\[(\d+)\] = 1'bx;[ \t]*\n")
    def remove_bit(match):
        name, index = match.groups()
        decl = re.compile(r'(?m)^  wire \[\d+:\d+\] '+name+r';$')
        body, ndecl = decl.subn('', text)
        uses = re.findall(r'\b'+name+r'\b(?:\s*\[(\d+)\])?', body)
        if ndecl != 1 or '' in uses or uses.count(index) != 1:
            raise ValueError('X drives a potentially used vector bit: '+name)
        return ''
    result, bits = plain.subn(remove_bit, result)
    count += bits
    if re.search(r"\d+'[bB][01xX]*[xX]", result):
        raise ValueError('Additional unresolved bits in mapped Verilog')
    return result, count


if __name__ == '__main__':
    for name in sys.argv[1:]:
        from native_inputs import ROOM
        assert name in CASES+FEEDBACK+ROOM
        src = OUT/(name+'.v')
        if name in ('score4','stripe4','lean4'):
            import json
            from native_inputs import DEST
            meta=json.loads((DEST/f'{name}.json').read_text())
            if (OUT/f'{name}-pins.v').exists():
                src=OUT/f'{name}-pins.v'
            assert hashlib.sha256(src.read_bytes()).hexdigest()==meta['sha256']
        data=src.read_text()
        clean, count = strip_dead_aliases(data)
        dest = OUT/(name+'-physical.v')
        dest.write_text(clean, newline='\n')
        print(name, 'dropped unused X aliases', count, 'physical SHA256',
              hashlib.sha256(dest.read_bytes()).hexdigest())
