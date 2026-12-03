#include "gx_internal.h"
#include "isa/big_endian.h"

namespace {

// Fast bulk path for GX_HLE_FIFO_WriteBurst while recording a display list into guest RAM.
bool WriteDisplayListBurst(const uint8_t* data, uint32_t sizeBytes) {
    GxDisplayListState& dl = g_dlRecordState;
    if (!dl.active || dl.base == 0 || dl.size == 0 || dl.writePtr == 0) {
        return true;
    }
    const uint64_t end = static_cast<uint64_t>(dl.base) + dl.size;
    if (static_cast<uint64_t>(dl.writePtr) + sizeBytes > end) {
        return false; // Let scalar WriteDisplayListData handle wrap-around.
    }
    try {
        uint32_t offset = 0;
        for (; offset + 4u <= sizeBytes; offset += 4u) {
            Memory::Write32(dl.writePtr, BigEndian::Read32(data + offset));
            dl.writePtr += 4u;
            dl.count += 4u;
        }
        if (offset + 2u <= sizeBytes) {
            Memory::Write16(dl.writePtr, BigEndian::Read16(data + offset));
            dl.writePtr += 2u;
            dl.count += 2u;
            offset += 2u;
        }
        if (offset < sizeBytes) {
            Memory::Write8(dl.writePtr, data[offset]);
            dl.writePtr += 1u;
            dl.count += 1u;
        }
    } catch (const Memory::AccessViolation&) {
    }
    return true;
}

// 2 KiB thread-local buffer matches gx_worker::kEarlyFlushBytes so an idle aurora-gx thread wakes
// mid-frame and overlaps decoding with the game thread.
constexpr uint32_t kDirectFifoCap = 2048u;
alignas(64) thread_local uint8_t t_directFifoBuf[kDirectFifoCap];
thread_local uint32_t t_directFifoLen = 0;

inline void AppendDirectFifoBytes(const void* src, uint32_t len) {
    if (len <= kDirectFifoCap - t_directFifoLen) [[likely]] {
        std::memcpy(t_directFifoBuf + t_directFifoLen, src, len);
        t_directFifoLen += len;
        return;
    }
    GX_HLE_FlushDirectFifo();
    if (len >= kDirectFifoCap) {
        EnsureAuroraFrameActive();
        GXMarkFrameWork();
        aurora_submit_guest_fifo(static_cast<const uint8_t*>(src), len);
        return;
    }
    std::memcpy(t_directFifoBuf, src, len);
    t_directFifoLen = len;
}

} // namespace

extern "C" void GX_HLE_FlushDirectFifo() {
    if (t_directFifoLen == 0) return;
    EnsureAuroraFrameActive();
    GXMarkFrameWork();
    aurora_submit_guest_fifo(t_directFifoBuf, t_directFifoLen);
    t_directFifoLen = 0;
}

extern "C" void GX_HLE_FIFO_Write8(uint8_t val) {
    if (!g3dn::g_recOn && !IsDisplayListActive() && t_directFifoLen < kDirectFifoCap) [[likely]] {
        t_directFifoBuf[t_directFifoLen++] = val;
        return;
    }
    if (g3dn::g_recOn) [[unlikely]] {
        g3dn::HleRec rec(g3dn::kRecFifo, &val, 1);
        if (rec.skip) return;
    }
    if (IsDisplayListActive()) [[unlikely]] {
        WriteDisplayListData(val, 1);
        return;
    }
    GX_HLE_FlushDirectFifo();
    t_directFifoBuf[t_directFifoLen++] = val;
}

extern "C" void GX_HLE_FIFO_Write16(uint16_t val) {
    const uint16_t be = __builtin_bswap16(val);
    if (!g3dn::g_recOn && !IsDisplayListActive() && t_directFifoLen <= kDirectFifoCap - 2u) [[likely]] {
        std::memcpy(t_directFifoBuf + t_directFifoLen, &be, 2u);
        t_directFifoLen += 2u;
        return;
    }
    if (g3dn::g_recOn) [[unlikely]] {
        g3dn::HleRec rec(g3dn::kRecFifo, reinterpret_cast<const uint8_t*>(&be), 2);
        if (rec.skip) return;
    }
    if (IsDisplayListActive()) [[unlikely]] {
        WriteDisplayListData(val, 2);
        return;
    }
    AppendDirectFifoBytes(&be, 2u);
}

extern "C" void GX_HLE_FIFO_Write32(uint32_t val) {
    const uint32_t be = __builtin_bswap32(val);
    if (!g3dn::g_recOn && !IsDisplayListActive() && t_directFifoLen <= kDirectFifoCap - 4u) [[likely]] {
        std::memcpy(t_directFifoBuf + t_directFifoLen, &be, 4u);
        t_directFifoLen += 4u;
        return;
    }
    if (g3dn::g_recOn) [[unlikely]] {
        g3dn::HleRec rec(g3dn::kRecFifo, reinterpret_cast<const uint8_t*>(&be), 4);
        if (rec.skip) return;
    }
    if (IsDisplayListActive()) [[unlikely]] {
        WriteDisplayListData(val, 4);
        return;
    }
    AppendDirectFifoBytes(&be, 4u);
}

extern "C" void GX_HLE_FIFO_WriteFloat(float val) {
    uint32_t raw;
    std::memcpy(&raw, &val, 4);
    GX_HLE_FIFO_Write32(raw);
}

extern "C" void GX_HLE_FIFO_WriteBurst(const uint8_t* data, uint32_t sizeBytes) {
    if (data == nullptr || sizeBytes == 0) {
        return;
    }
    if (g3dn::g_recOn) [[unlikely]] {
        g3dn::HleRec rec(g3dn::kRecFifo, data, sizeBytes);
        if (rec.skip) return;
    }
    if (IsDisplayListActive()) [[unlikely]] {
        if (!WriteDisplayListBurst(data, sizeBytes)) {
            for (uint32_t i = 0; i < sizeBytes; ++i) {
                WriteDisplayListData(data[i], 1);
            }
        }
        return;
    }
    AppendDirectFifoBytes(data, sizeBytes);
}
