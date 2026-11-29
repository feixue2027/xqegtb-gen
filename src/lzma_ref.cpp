// lzma_ref.cpp - see lzma_ref.h
#include "lzma_ref.h"

extern "C" {
#include "../third_party/lzma/LzmaEnc.h"
#include "../third_party/lzma/LzmaDec.h"
}

#include <cstdlib>
#include <cstring>
#include <vector>

namespace xq {

const uint8_t kLzdtProps[5] = { 0x5D, 0x00, 0x00, 0x10, 0x00 };  // lc3 lp0 pb2, dict 1 MiB

namespace {

void* sz_alloc(ISzAllocPtr, size_t size) { return std::malloc(size); }
void sz_free(ISzAllocPtr, void* address) { std::free(address); }
ISzAlloc g_alloc = { sz_alloc, sz_free };

} // namespace

LzmaRefEncoder::LzmaRefEncoder() {
    CLzmaEncHandle h = LzmaEnc_Create(&g_alloc);
    if (!h) return;
    CLzmaEncProps props;
    LzmaEncProps_Init(&props);
    props.level = 5;
    props.dictSize = 1u << 20;
    props.lc = 3;
    props.lp = 0;
    props.pb = 2;
    props.numThreads = 1;
    props.writeEndMark = 0;
    if (LzmaEnc_SetProps(h, &props) != SZ_OK) {
        LzmaEnc_Destroy(h, &g_alloc, &g_alloc);
        return;
    }
    handle_ = h;
}

LzmaRefEncoder::~LzmaRefEncoder() {
    if (handle_) LzmaEnc_Destroy((CLzmaEncHandle)handle_, &g_alloc, &g_alloc);
}

size_t LzmaRefEncoder::encode(const uint8_t* src, size_t srcLen,
                              uint8_t* dst, size_t dstCapacity) {
    if (srcLen == 0 || !handle_) return 0;
    size_t dstLen = dstCapacity;
    const SRes res = LzmaEnc_MemEncode((CLzmaEncHandle)handle_,
                                       dst, &dstLen, src, srcLen,
                                       0, nullptr, &g_alloc, &g_alloc);
    return res == SZ_OK ? dstLen : 0;
}

size_t lzma_ref_encode(const uint8_t* src, size_t srcLen,
                       uint8_t* dst, size_t dstCapacity) {
    if (srcLen == 0) return 0;
    LzmaRefEncoder enc;
    return enc.encode(src, srcLen, dst, dstCapacity);
}

bool lzma_ref_decode(const uint8_t* props,
                     const uint8_t* src, size_t srcLen,
                     uint8_t* dst, size_t dstLen) {
    if (dstLen == 0) return true;
    if (srcLen < 5) return false;

    size_t outLen = dstLen;
    size_t inLen = srcLen;
    ELzmaStatus status = LZMA_STATUS_NOT_SPECIFIED;
    const SRes res = LzmaDecode(dst, &outLen, src, &inLen, props, 5,
                                LZMA_FINISH_ANY, &status, &g_alloc);
    if (res != SZ_OK) return false;
    return outLen == dstLen;
}

} // namespace xq
