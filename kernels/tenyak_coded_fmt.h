// Layout constants of the lossless 12-bit coded BF16 weight format (#60), shared
// by the coded skinny GEMV (tenyak_skinny_coded.cuh) and the device packer
// (tenyak_codec.cu).  C++ only; not part of the extern "C" surface.
//
// A coded matrix W[n][k] (bf16) is stored per (row, K slice ks, block b):
//
//   one block = 32 lanes x 4 chunks x 8 weights = 1024 weights = 1552 bytes
//     [0,1024)     low bytes  [lane][t][8]      (bit 0 of the exponent + 7 mantissa bits, raw)
//     [1024,1536)  codes      [lane][t] u32     byte j = nib(w_j) | nib(w_{j+4}) << 4
//     [1536,1552)  trailer    u32 cnt, u32 e0, e1, e2
//
//   nib(w) = sign << 3 | clamp(e7(w) - base, 0, 7), e7 = exponent bits 7..1
//   (bits 14..8 of the bf16), `base` one per matrix (0..120).  A weight whose
//   e7 is outside [base, base+7] is an *escape*: it decodes clamped, then the
//   trailer patches the exact high byte in before the multiply.
//   cnt = number of escapes (0..3); entry = (lane << 5 | t << 3 | e) << 8 | high byte.
//   cnt == 0xffffffff: more than 3 escapes, the block is stored raw in
//   rawtab[e0][lane][t] (uint4 each, 2048 bytes per block) and the codes are ignored.
//
// Local chunk i of K slice ks (global chunk c = ks * per + i, per = ceil(chunks / KS))
// sits in lane i % 32, q = i / 32, block q / 4, t = q % 4: a lane keeps the
// chunks c0 + lane, c0 + lane + 32, ... in increasing K, exactly as k_skinny
// walks them, so the fmaf chain (and every output bit) is the raw kernel's.
#pragma once

namespace ty_coded {
constexpr int BLK = 1552;               // bytes per block
constexpr int BLK_CHUNKS = 128;         // 16-byte chunks per block
constexpr int BLK_WEIGHTS = 1024;
constexpr int TRAILER_OFF = 1536;
constexpr int RAW_BLK_BYTES = 2048;     // one raw block in rawtab
// Inkling's and NemoChonk's K sizes use three chunks per lane (768 weights,
// 1,168 B): 768, 1,536, 2,304 and 3,072 columns divide into whole three-chunk
// blocks per K slice.  The remaining shapes keep the four-chunk format.
constexpr int chunks_per_lane(int k) {
    return k == 2304 || k == 3072 || k == 1536 || k == 768 ? 3 : 4;
}
template <int T> struct BlockFormat {
    static constexpr int Chunks = 32 * T;
    static constexpr int Weights = Chunks * 8;
    static constexpr int Trailer = Weights * 3 / 2;
    static constexpr int Bytes = Trailer + 16;
};
constexpr unsigned RAW_FLAG = 0xffffffffu;
constexpr int MAX_ESC = 3;              // escapes a trailer can patch
}  // namespace ty_coded
