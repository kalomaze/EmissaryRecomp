#pragma once

#include <cstdint>

namespace FighterOutline {
// ScnObj -> soModelModuleScnObjCallback -> soModelModuleImpl -> soModuleAccesser -> StageObject.
// A shadow can share the callback; only the owning module's main scene model is eligible.
template <class Read32>
bool IsMainFighterModel(uint32_t sceneModel, Read32 read) {
    uint32_t callback = 0, module = 0, mainModel = 0, accessor = 0, actor = 0, taskFlags = 0;
    return sceneModel != 0 && read(sceneModel + 0xD4, callback) && callback != 0 &&
           read(callback + 4, module) && module != 0 && callback == module + 0x34 &&
           read(module + 0x0C, mainModel) && mainModel == sceneModel &&
           read(module + 0xC8, accessor) && accessor != 0 &&
           read(accessor + 8, actor) && actor != 0 && read(actor + 0x2C, taskFlags) &&
           ((taskFlags >> 7) & 0xFF) == 0x0A; // gfTask::Category_Fighter
}
} // namespace FighterOutline
