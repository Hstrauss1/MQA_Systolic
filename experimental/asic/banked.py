"""Generate the alternate KV-storage top without changing the measured reference."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]


def generate():
    original=(ROOT/'experimental/rtl/linked_array.v').read_text()
    src=original.replace('module linked_array #','module banked_array #')
    old='stationary_kv #(.W(W)) store('
    assert src.count(old)==1
    src=src.replace(old,'''stationary_kv_sram #(.W(W)) store(
            .reset(reset),.start(start_valid && start_ready),
            .take_k(qk_valid && qk_ready),.take_v(uv_valid && uv_ready),''')
    path=ROOT/'results/asic/banked_array.v'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(src,newline='\n')
    return path


if __name__=='__main__':
    print(generate())
