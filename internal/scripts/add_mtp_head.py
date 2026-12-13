#!/usr/bin/env python3
# add_mtp_head.py <src.gguf> <dst.gguf> [type]
# Copy a GGUF and add blk.<nextn>.nextn.shared_head_head.weight: the MTP draft
# head's own LM head, requantized from output.weight (default Q4_0). The target
# keeps output.weight unchanged; only the drafter reads the new tensor.
import sys
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__file__), '..', '..', 'gguf-py'))
import numpy as np
import gguf
from gguf import quants, GGMLQuantizationType as T

src, dst = sys.argv[1], sys.argv[2]
qtype = T[sys.argv[3]] if len(sys.argv) > 3 else T.Q4_0

r = gguf.GGUFReader(src)
arch = r.fields['general.architecture'].contents()
n_nextn = int(r.fields[f'{arch}.nextn_predict_layers'].contents())
n_all = int(r.fields[f'{arch}.block_count'].contents())
il = n_all - n_nextn
name = f'blk.{il}.nextn.shared_head_head.weight'
assert not any(t.name == name for t in r.tensors), f'{name} already present'

out = next(t for t in r.tensors if t.name == 'output.weight')
n_rows = int(out.shape[1])
print(f'{arch}: nextn block {il}, output.weight {out.tensor_type.name} {list(map(int, out.shape))} -> {name} {qtype.name}', flush=True)

chunks = []
step = 8192
for r0 in range(0, n_rows, step):
    f = quants.dequantize(out.data[r0:r0 + step], out.tensor_type)
    chunks.append(quants.quantize(f.astype(np.float32), qtype))
    if (r0 // step) % 8 == 0:
        print(f'  rows {r0}/{n_rows}', flush=True)
head = np.concatenate(chunks, axis=0)
del chunks

w = gguf.GGUFWriter(dst, arch, endianess=r.endianess)
for field in r.fields.values():
    if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith('GGUF.'):
        continue
    vt = field.types[0]
    st = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
    w.add_key_value(field.name, field.contents(), vt, sub_type=st)

for t in r.tensors:
    w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
w.add_tensor_info(name, head.shape, head.dtype, head.nbytes, qtype)

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_ti_data_to_file()
for t in r.tensors:
    w.write_tensor_data(t.data, tensor_endianess=r.endianess)
w.write_tensor_data(head)
w.close()
print('done', dst, flush=True)
