// lz4.cpp - LZ4 raw block support on top of the reference LZ4 v1.9.4.
//
// GenNewTb 18.2 compresses each .lzw block with LZ4 HC at maximum level
// (LZ4HC_CLEVEL_MAX); the streaming API with a per-stream 32 KiB dictionary is
// used for large tables.  Using the same library and level reproduces the
// reference chunks byte for byte.
#include "lz4.h"

#include <cstring>
#include <vector>

#define LZ4_HC_STATIC_LINKING_ONLY
extern "C" {
#include "../third_party/lz4/lz4.h"
#include "../third_party/lz4/lz4hc.h"
}

namespace xq {

bool lz4_decompress_raw(const uint8_t* src, size_t srcBytes,
                        const uint8_t* dict, size_t dictBytes,
                        uint8_t* dst, size_t dstBytes) {
    LZ4_streamDecode_t* s = LZ4_createStreamDecode();
    if (!s) return false;
    bool ok = false;
    if (dictBytes) {
        LZ4_setStreamDecode(s, (const char*)dict, (int)dictBytes);
    } else {
        LZ4_setStreamDecode(s, nullptr, 0);
    }
    int written = 0;
    // A single raw block; with a dictionary the decoder keeps the virtual
    // history so back-references may start inside the dictionary.
    written = LZ4_decompress_safe_continue(s, (const char*)src, (char*)dst,
                                           (int)srcBytes, (int)dstBytes);
    ok = written == (int)dstBytes;
    LZ4_freeStreamDecode(s);
    return ok;
}

size_t lz4_compress_raw(const uint8_t* src, size_t srcBytes,
                        const uint8_t* dict, size_t dictBytes,
                        uint8_t* dst, size_t dstCapacity) {
    if (srcBytes == 0) return 0;
    if (srcBytes > (size_t)0x7FFFFFFF) return 0;

    LZ4_streamHC_t* s = LZ4_createStreamHC();
    if (!s) return 0;
    LZ4_resetStreamHC_fast(s, LZ4HC_CLEVEL_MAX);
    if (dictBytes) LZ4_loadDictHC(s, (const char*)dict, (int)dictBytes);
    const int n = LZ4_compress_HC_continue(s, (const char*)src, (char*)dst,
                                           (int)srcBytes, (int)dstCapacity);
    LZ4_freeStreamHC(s);
    return n > 0 ? (size_t)n : 0;
}

void lz4_compress_with_dict(const std::vector<uint8_t>& src,
                            const std::vector<uint8_t>& dict,
                            std::vector<uint8_t>& out) {
    out.resize((size_t)LZ4_compressBound((int)src.size()) + 64);
    size_t n = lz4_compress_raw(src.data(), src.size(),
                                dict.data(), dict.size(),
                                out.data(), out.size());
    if (n == 0) {
        // Fallback: pure-literal encoding (always decodable).
        out.clear();
        size_t pos = 0;
        while (pos < src.size()) {
            size_t lit = src.size() - pos;
            if (lit > 65535) lit = 65535;
            out.push_back((uint8_t)((lit >= 15) ? 0xF0 : (lit << 4)));
            size_t l = lit;
            if (l >= 15) { l -= 15; while (l >= 255) { out.push_back(255); l -= 255; } out.push_back((uint8_t)l); }
            out.insert(out.end(), src.begin() + pos, src.begin() + pos + lit);
            pos += lit;
            if (pos < src.size()) { out.push_back(0x40); out.push_back(0x01); out.push_back(0x00); }
        }
        return;
    }
    out.resize(n);
}

Lz4HcDict::~Lz4HcDict() {
    if (stream_) LZ4_freeStreamHC(static_cast<LZ4_streamHC_t*>(stream_));
}

void Lz4HcDict::clear() {
    bytes_.clear();
    bytes_.shrink_to_fit();
    if (stream_) {
        LZ4_freeStreamHC(static_cast<LZ4_streamHC_t*>(stream_));
        stream_ = nullptr;
    }
}

bool Lz4HcDict::load(const uint8_t* dict, size_t dictBytes) {
    if (!dict || dictBytes == 0) {
        clear();
        return false;
    }
    constexpr size_t kMaxDict = 65536;
    if (dictBytes > kMaxDict) {
        dict += (dictBytes - kMaxDict);
        dictBytes = kMaxDict;
    }
    bytes_.assign(dict, dict + dictBytes);
    if (!stream_) {
        stream_ = LZ4_createStreamHC();
        if (!stream_) {
            bytes_.clear();
            return false;
        }
    }
    auto* s = static_cast<LZ4_streamHC_t*>(stream_);
    LZ4_initStreamHC(s, sizeof(LZ4_streamHC_t));
    LZ4_setCompressionLevel(s, LZ4HC_CLEVEL_MAX);
    LZ4_loadDictHC(s, reinterpret_cast<const char*>(bytes_.data()), (int)bytes_.size());
    return true;
}

Lz4HcEncoder::Lz4HcEncoder() {
    stream_ = LZ4_createStreamHC();
}

Lz4HcEncoder::~Lz4HcEncoder() {
    if (stream_) LZ4_freeStreamHC(static_cast<LZ4_streamHC_t*>(stream_));
}

void Lz4HcEncoder::compress_block(const uint8_t* src, size_t srcBytes, std::vector<uint8_t>& out,
                                  const Lz4HcDict* dict, int level) {
    out.resize((size_t)LZ4_compressBound((int)srcBytes) + 64);
    int n = 0;
    if (stream_ && srcBytes > 0 && srcBytes <= (size_t)0x7FFFFFFF) {
        auto* s = static_cast<LZ4_streamHC_t*>(stream_);
        const int cLevel = (level > 0) ? level : LZ4HC_CLEVEL_MAX;
        LZ4_resetStreamHC_fast(s, cLevel);
        if (dict && !dict->empty()) {
            LZ4_attach_HC_dictionary(s, static_cast<const LZ4_streamHC_t*>(dict->raw_stream()));
        }
        n = LZ4_compress_HC_continue(s, (const char*)src, (char*)out.data(),
                                     (int)srcBytes, (int)out.size());
    }
    if (n <= 0) {
        // Fallback: pure-literal encoding (always decodable).
        out.clear();
        size_t pos = 0;
        while (pos < srcBytes) {
            size_t lit = srcBytes - pos;
            if (lit > 65535) lit = 65535;
            out.push_back((uint8_t)((lit >= 15) ? 0xF0 : (lit << 4)));
            size_t l = lit;
            if (l >= 15) { l -= 15; while (l >= 255) { out.push_back(255); l -= 255; } out.push_back((uint8_t)l); }
            out.insert(out.end(), src + pos, src + pos + lit);
            pos += lit;
            if (pos < srcBytes) { out.push_back(0x40); out.push_back(0x01); out.push_back(0x00); }
        }
        return;
    }
    out.resize((size_t)n);
}

size_t lz4_fast_compress_bound(size_t srcBytes) {
    return (size_t)LZ4_compressBound((int)srcBytes);
}

size_t lz4_fast_compress(const uint8_t* src, size_t srcBytes,
                         uint8_t* dst, size_t dstCapacity) {
    if (srcBytes == 0) return 0;
    const int n = LZ4_compress_default((const char*)src, (char*)dst,
                                       (int)srcBytes, (int)dstCapacity);
    return n > 0 ? (size_t)n : 0;
}

bool lz4_fast_decompress(const uint8_t* src, size_t srcBytes,
                         uint8_t* dst, size_t dstBytes) {
    if (dstBytes == 0) return true;
    const int n = LZ4_decompress_safe((const char*)src, (char*)dst,
                                      (int)srcBytes, (int)dstBytes);
    return n == (int)dstBytes;
}

} // namespace xq
