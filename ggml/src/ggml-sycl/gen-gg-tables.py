#!/usr/bin/env python3
# [a770] writes gg-tables.hpp (the half-precision SLM tables of the grouped GEMM decodes) from ggml-common.h
# usage: python3 gen-gg-tables.py  (from ggml/src/ggml-sycl)
import re
import struct

src = open('../ggml-common.h').read()
m = re.search(r'GGML_TABLE_BEGIN\(uint32_t, iq3xxs_grid, 256\)(.*?)GGML_TABLE_END', src, re.S)
grid = [int(x, 16) for x in re.findall(r'0x[0-9a-fA-F]+', m.group(1))]
assert len(grid) == 256


def hbits(v):
    return struct.unpack('<H', struct.pack('<e', float(v)))[0]


def table(rows):
    return ['    ' + ', '.join(rows[i:i + 4]) + ',' for i in range(0, len(rows), 4)]


out = ['// [a770] generated from ggml-common.h (iq3xxs_grid) by gen-gg-tables.py: SLM tables of the grouped GEMM decode,',
       '// see fused-gemm-esimd.cpp', '#pragma once', '#include <cstdint>', '',
       '// iq3xxs_grid entry e as 4 halves (byte b of the entry at bits 16b)',
       'alignas(64) static const uint64_t gg_iq3xxs_grid_h[256] = {']
rows = []
for g in grid:
    q = 0
    for b in range(4):
        q |= hbits((g >> (8 * b)) & 255) << (16 * b)
    rows.append('0x%016xull' % q)
out += table(rows) + ['};', '']
out += ['// the 7-bit sign index s of iq2/iq3 (ksigns_iq2xs: s with its parity as bit 7) as 8 half sign masks, 2 qwords',
        'alignas(64) static const uint64_t gg_ksigns_h[256] = {']
rows = []
for s in range(128):
    ks = s | ((bin(s).count('1') & 1) << 7)
    for q in range(2):
        v = 0
        for b in range(4):
            if (ks >> (4 * q + b)) & 1:
                v |= 0x8000 << (16 * b)
        rows.append('0x%016xull' % v)
out += table(rows) + ['};', '']
m = re.search(r'GGML_TABLE_BEGIN\(uint64_t, iq2s_grid, 1024\)(.*?)GGML_TABLE_END', src, re.S)
g2 = [int(x, 16) for x in re.findall(r'0x[0-9a-fA-F]+', m.group(1))]
assert len(g2) == 1024
out += ['// iq2s_grid entry e as 8 halves, 2 qwords (byte b of the entry at bits 16b)',
        'alignas(64) static const uint64_t gg_iq2s_grid_h[2048] = {']
rows = []
for g in g2:
    for q in range(2):
        v = 0
        for b in range(4):
            v |= hbits((g >> (8 * (4 * q + b))) & 255) << (16 * b)
        rows.append('0x%016xull' % v)
out += table(rows) + ['};', '']
out += ['// a sign byte (bit b negates value b) as 8 half sign masks, 2 qwords',
        'alignas(64) static const uint64_t gg_signs8_h[512] = {']
rows = []
for sb in range(256):
    for q in range(2):
        v = 0
        for b in range(4):
            if (sb >> (4 * q + b)) & 1:
                v |= 0x8000 << (16 * b)
        rows.append('0x%016xull' % v)
out += table(rows) + ['};']
open('gg-tables.hpp', 'w').write('\n'.join(out) + '\n')
