#include "gx/pipeline.hpp"
#include "gx/command_processor.hpp"
#include <dolphin/gx/GXCommandList.h>
#include <dolphin/gx/GXAurora.h>

#include <iostream>

using namespace aurora::gx;

int main() {
    PipelineConfig model{};
    model.shaderConfig.attrs[GX_VA_PNMTXIDX].attrType = GX_DIRECT;
    model.shaderConfig.attrs[GX_VA_NRM].attrType = GX_INDEX16;
    model.cullMode = GX_CULL_BACK;
    model.depthCompare = model.depthUpdate = model.colorUpdate = true;
    const auto check = [](bool ok, const char* message) {
        if (!ok) std::cerr << message << '\n';
        return ok;
    };
    for (const auto cull : {GX_CULL_NONE, GX_CULL_FRONT, GX_CULL_BACK}) {
        model.cullMode = cull;
        const auto hull = outline_pipeline_config(model);
        if (!check(hull.has_value() && hull->shaderConfig.outlineHull &&
                   hull->cullMode == (cull == GX_CULL_FRONT ? GX_CULL_BACK : GX_CULL_FRONT),
                   "opaque skinned model did not get the opposite-cull shell")) return 1;
        if (!check(!model.shaderConfig.outlineHull && model.cullMode == cull,
                   "shell selection modified the game's original draw")) return 1;
    }
    for (int reason = 0; reason < 9; ++reason) {
        auto excluded = model;
        switch (reason) {
        case 0: excluded.shaderConfig.attrs[GX_VA_PNMTXIDX].attrType = GX_NONE; break; // stage/HUD
        case 1: excluded.shaderConfig.attrs[GX_VA_NRM].attrType = GX_NONE; break;
        case 2: excluded.shaderConfig.lineMode = 1; break;
        case 3: excluded.shaderConfig.zTexture = 1; break;
        case 4: excluded.cullMode = GX_CULL_ALL; break;
        case 5: excluded.blendMode = GX_BM_BLEND; break; // translucent effects
        case 6: excluded.depthCompare = false; break;
        case 7: excluded.depthUpdate = false; break;
        case 8: excluded.colorUpdate = false; break;
        }
        if (!check(!outline_pipeline_config(excluded), "excluded draw got an outline shell")) return 1;
    }
    const auto tag = [](bool fighter) {
        const uint8_t bytes[]{GX_LOAD_AURORA, 0, GX_LOAD_AURORA_OUTLINE_CHARACTER, uint8_t(fighter), 0x42, 0xC8, 0, 0};
        return aurora::gx::fifo::process(bytes, sizeof(bytes), true) == sizeof(bytes);
    };
    auto& state = g_gxState;
    state.outlineCharacter = false;
    state.outlineDistance = 0.0f;
    state.stateDirty = false;
    if (!check(tag(true) && state.outlineCharacter && state.outlineDistance == 100.0f && state.stateDirty,
               "fighter boundary did not break draw merging")) return 1;
    state.stateDirty = false;
    if (!check(tag(true) && !state.stateDirty, "unchanged owner unnecessarily broke draw merging")) return 1;
    if (!check(tag(false) && !state.outlineCharacter && state.stateDirty,
               "stage boundary retained fighter ownership or allowed merging")) return 1;
    return 0;
}
