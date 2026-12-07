// SPDX-License-Identifier: GPL-2.0-or-later
#include "gx_fifo.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace gc {
namespace {

uint32_t Be32(const uint8_t* p) { return (uint32_t{p[0]} << 24) | (uint32_t{p[1]} << 16) | (uint32_t{p[2]} << 8) | p[3]; }
uint32_t Be16(const uint8_t* p) { return (uint32_t{p[0]} << 8) | p[1]; }

constexpr uint32_t kCompSize[8] = {1, 1, 2, 2, 4, 4, 4, 4};  // u8 s8 u16 s16 float (rest invalid: float-sized)
constexpr uint32_t kColorSize[8] = {2, 3, 4, 2, 3, 4, 4, 4};  // 565 888 888x 4444 6666 8888
constexpr uint32_t IndexSize(uint32_t type) { return type == 2 ? 1 : type == 3 ? 2 : 0; }

}  // namespace

uint32_t GxFifo::VertexSize(uint32_t vat) {
    if (!(vertexSizeValid_ & (1u << vat))) {
        vertexSize_[vat] = ComputeVertexSize(vat);
        vertexSizeValid_ |= uint8_t(1u << vat);
    }
    return vertexSize_[vat];
}

uint32_t GxFifo::ComputeVertexSize(uint32_t vat) const {
    const uint32_t a = vatA_[vat], b = vatB_[vat], c = vatC_[vat];
    uint32_t size = 0;
    // Matrix indices: PNMTXIDX and TEX0..7MTXIDX, one byte each when present.
    for (uint32_t i = 0; i < 9; ++i) size += (vcdLo_ >> i) & 1u;
    auto attr = [&](uint32_t type, uint32_t direct, uint32_t indexCount = 1) {
        if (type == 1) size += direct;
        else size += IndexSize(type) * indexCount;
    };
    // Position: XY / XYZ.
    attr((vcdLo_ >> 9) & 3u, ((a & 1u) ? 3u : 2u) * kCompSize[(a >> 1) & 7u]);
    // Normal: N or NBT (9 components); NBT indexed with NRMIDX3 takes three indices.
    {
        const uint32_t type = (vcdLo_ >> 11) & 3u;
        const bool nbt = (a >> 9) & 1u;
        const uint32_t comp = kCompSize[(a >> 10) & 7u];
        attr(type, (nbt ? 9u : 3u) * comp, (nbt && ((a >> 31) & 1u)) ? 3u : 1u);
    }
    attr((vcdLo_ >> 13) & 3u, kColorSize[(a >> 14) & 7u]);
    attr((vcdLo_ >> 15) & 3u, kColorSize[(a >> 18) & 7u]);
    // Texture coordinates: S or ST.
    const uint32_t texCnt[8] = {(a >> 21) & 1u, b & 1u, (b >> 9) & 1u, (b >> 18) & 1u, (b >> 27) & 1u,
                                (c >> 5) & 1u, (c >> 14) & 1u, (c >> 23) & 1u};
    const uint32_t texFmt[8] = {(a >> 22) & 7u, (b >> 1) & 7u, (b >> 10) & 7u, (b >> 19) & 7u, (b >> 28) & 7u,
                                (c >> 6) & 7u, (c >> 15) & 7u, (c >> 24) & 7u};
    for (uint32_t t = 0; t < 8; ++t) attr((vcdHi_ >> (2 * t)) & 3u, (texCnt[t] ? 2u : 1u) * kCompSize[texFmt[t]]);
    return size;
}

uint32_t GxFifo::Walk(const uint8_t* p, uint32_t n, bool fromDl, int depth) {
    if (n < 1) return 0;
    const uint8_t op = p[0];
    switch (op) {
        case 0x00: return 1;                // NOP
        case 0x48: return 1;                // invalidate vertex cache
        case 0x08: {                        // CP register load
            if (n < 6) return 0;
            const uint8_t reg = p[1];
            const uint32_t v = Be32(p + 2);
            cp[reg] = v;
            if (reg == 0x50) { vcdLo_ = v; vertexSizeValid_ = 0; }
            else if (reg == 0x60) { vcdHi_ = v; vertexSizeValid_ = 0; }
            else if ((reg & 0xF8) == 0x70) { vatA_[reg & 7] = v; vertexSizeValid_ &= uint8_t(~(1u << (reg & 7))); }
            else if ((reg & 0xF8) == 0x80) { vatB_[reg & 7] = v; vertexSizeValid_ &= uint8_t(~(1u << (reg & 7))); }
            else if ((reg & 0xF8) == 0x90) { vatC_[reg & 7] = v; vertexSizeValid_ &= uint8_t(~(1u << (reg & 7))); }
            return 6;
        }
        case 0x10: {  // XF load: count-1 in bits 16..19, address in bits 0..15
            if (n < 5) return 0;
            const uint32_t head = Be32(p + 1);
            const uint32_t count = ((head >> 16) & 0xFu) + 1u, addr = head & 0xFFFFu;
            const uint32_t len = 5 + 4 * count;
            if (n < len) return 0;
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t a = addr + i, v = Be32(p + 5 + 4 * i);
                if (a < 0x1000) xf[a] = v;
                else if (a - 0x1000 < 88) xfRegs[a - 0x1000] = v;
            }
            return len;
        }
        case 0x20: case 0x28: case 0x30: case 0x38: {  // indexed XF loads from CP arrays 12..15
            if (n < 5) return 0;
            const uint32_t v = Be32(p + 1);
            const uint32_t arr = 12 + ((op >> 3) - 4), index = v >> 16, size = ((v >> 12) & 0xF) + 1, addr = v & 0xFFF;
            if (ram) {
                const uint8_t* src = Ram((cp[0xA0 + arr] & 0x03FFFFFFu) + index * (cp[0xB0 + arr] & 0xFFFu));
                for (uint32_t i = 0; i < size; ++i)
                    if (addr + i < 0x1000) xf[addr + i] = Be32(src + 4 * i);
            }
            return 5;
        }
        case 0x40: {  // call display list
            if (n < 9) return 0;
            const uint32_t addr = Be32(p + 1) & 0x01FFFFE0u, size = Be32(p + 5);
            ++dlCalls;
            if (depth == 0 && ram && size > 0 && size < (8u << 20)) {  // walked in place in guest RAM
                const uint8_t* dl = Ram(addr);
                uint32_t off = 0;
                while (off < size) {
                    const uint32_t len = Walk(dl + off, size - off, true, depth + 1);
                    if (len == 0) break;
                    off += len;
                }
            }
            return 9;
        }
        case 0x61: {  // BP write (0xFE: the mask for the next write)
            if (n < 5) return 0;
            const uint32_t w = Be32(p + 1);
            const uint8_t reg = static_cast<uint8_t>(w >> 24);
            ++bpWrites;
            if (reg == 0xFE) { bpMask_ = w & 0xFFFFFFu; return 5; }
            const uint32_t v = (bp[reg] & ~bpMask_) | (w & bpMask_ & 0xFFFFFFu);
            bpMask_ = 0xFFFFFF;
            bp[reg] = v;
            if (reg == 0x65 && ram) {  // TLUT load: line_count x 32 bytes from tlut_src << 5 to tmem_addr << 9
                const uint32_t dst = (v & 0x3FFu) << 9, bytes = ((v >> 10) & 0x7FFu) * 32u;
                if (dst + bytes <= tmem.size()) std::memcpy(tmem.data() + dst, Ram(bp[0x64] << 5), bytes);
            }
            if (reg == 0x63 && v != 0 && ram) {  // TMEM preload (GXPreLoadEntireTexture), as Dolphin's BPStructs does
                const uint8_t* src = Ram(bp[0x60] << 5);
                uint32_t even = bp[0x61] * 32u, odd = bp[0x62] * 32u;
                const uint32_t count = v & 0x7FFFu, type = (v >> 15) & 3u;
                if (type != 3) {  // one bank
                    if (even < tmem.size()) std::memcpy(tmem.data() + even, src, std::min<size_t>(count * 32u, tmem.size() - even));
                } else {  // RGBA8: each 64-byte block's AR half to the even bank, its GB half to the odd one
                    for (uint32_t i = 0; i < count && even + 32 <= tmem.size() && odd + 32 <= tmem.size(); ++i) {
                        std::memcpy(tmem.data() + even, src + 64 * i, 32);
                        std::memcpy(tmem.data() + odd, src + 64 * i + 32, 32);
                        even += 32;
                        odd += 32;
                    }
                }
            }
            if (onBp) onBp(onBpUser, reg, v, fromDl);
            if (reg == 0x52 && (v & (1u << 14))) { ++xfbCopies; frameEnd_ = true; }  // EFB copy to the XFB
            return 5;
        }
        default:
            if (op >= 0x80 && op < 0xC0) {  // draw primitive: vat in bits 0..2, u16 vertex count
                if (n < 3) return 0;
                const uint32_t count = Be16(p + 1);
                const uint32_t len = 3 + count * VertexSize(op & 7u);
                if (n < len) return 0;
                ++draws;
                vertices += count;
                return len;
            }
            ++unknownOps;
            return 1;  // resync byte by byte, as Dolphin's "unknown opcode" path skips
    }
}

void GxFifo::RecordDff(const std::string& path, uint32_t from, uint32_t count, const std::string& gameId) {
    dffPath_ = path;
    dffFrom_ = from;
    dffCount_ = count;
    dffGame_ = gameId;
}

void GxFifo::BeginDffFrame() {
    aurora::dff::FrameInfo f;
    aurora::dff::MemoryUpdate mu;
    mu.fifoPosition = 0;
    mu.address = 0;
    mu.type = aurora::dff::MemoryUpdateType::TextureMap;
    mu.data.assign(Ram(0), Ram(0) + aurora::dff::kMem1RetailSize);
    f.memoryUpdates.push_back(std::move(mu));
    dff_.frames.push_back(std::move(f));
}

void GxFifo::EndFrame() {
    if (dffPath_.empty() || recordDone) return;
    if (recording_) {
        if (dff_.frames.size() >= dffCount_) {
            std::string err;
            if (!dff_.save(dffPath_, &err)) std::fprintf(stderr, "[dff] save failed: %s\n", err.c_str());
            else std::fprintf(stderr, "[dff] wrote %s: %zu frames\n", dffPath_.c_str(), dff_.frames.size());
            recording_ = false;
            recordDone = true;
            dff_.frames.clear();
            return;
        }
        BeginDffFrame();
        return;
    }
    if (xfbCopies == dffFrom_) {  // the snapshot: the state after this frame's last command
        std::copy(std::begin(bp), std::end(bp), dff_.bpMem.begin());
        std::copy(std::begin(cp), std::end(cp), dff_.cpMem.begin());
        std::copy(std::begin(xf), std::end(xf), dff_.xfMem.begin());
        std::copy(std::begin(xfRegs), std::end(xfRegs), dff_.xfRegs.begin());
        dff_.texMem = tmem;
        dff_.setIsWii(false);
        dff_.mem1Size = aurora::dff::kMem1RetailSize;
        dff_.mem2Size = 0;
        dff_.gameId = dffGame_;
        recording_ = true;
        BeginDffFrame();
    }
}

uint32_t GxFifo::WalkRun(const uint8_t* p, uint32_t n) {
    uint32_t off = 0;
    while (off < n) {
        const uint32_t len = Walk(p + off, n - off, false, 0);
        if (len == 0) break;
        if (recording_ && !dff_.frames.empty())
            dff_.frames.back().fifoData.insert(dff_.frames.back().fifoData.end(), p + off, p + off + len);
        if (frameEnd_) {  // the XFB copy is its frame's last command
            frameEnd_ = false;
            EndFrame();
        }
        off += len;
    }
    return off;
}

void GxFifo::Push(const uint8_t* bytes, uint32_t size) {
    // Commands are walked straight from the delivered bytes; only one cut by the end of a run is carried over.
    if (!pending_.empty()) {
        pending_.insert(pending_.end(), bytes, bytes + size);
        const uint32_t done = WalkRun(pending_.data(), static_cast<uint32_t>(pending_.size()));
        pending_.erase(pending_.begin(), pending_.begin() + done);
        return;
    }
    const uint32_t done = WalkRun(bytes, size);
    pending_.assign(bytes + done, bytes + size);
}

}  // namespace gc
