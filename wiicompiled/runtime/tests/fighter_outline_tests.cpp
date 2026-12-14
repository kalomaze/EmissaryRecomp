#include "fighter_outline.h"

#include <iostream>
#include <unordered_map>

int main() {
    constexpr uint32_t model = 0x90001000, module = 0x90002000, accessor = 0x90003000, actor = 0x90004000;
    std::unordered_map<uint32_t, uint32_t> memory{
        {model + 0xD4, module + 0x34}, {module + 0x38, module}, {module + 0x0C, model},
        {module + 0xC8, accessor}, {accessor + 8, actor}, {actor + 0x2C, (0x0Au << 7) | 0x46020000u},
    };
    const auto read = [&](uint32_t address, uint32_t& value) {
        const auto it = memory.find(address);
        if (it == memory.end()) return false;
        value = it->second;
        return true;
    };
    if (!FighterOutline::IsMainFighterModel(model, read)) {
        std::cerr << "fighter's main scene model was excluded\n";
        return 1;
    }
    for (const uint32_t category : {0x02, 0x06, 0x0B, 0x0C, 0x21}) {
        memory[actor + 0x2C] = (category << 7) | 0x46020000u;
        if (FighterOutline::IsMainFighterModel(model, read)) {
            std::cerr << "non-fighter owner was included\n";
            return 1;
        }
    }
    memory[actor + 0x2C] = 0x0Au << 7;
    const uint32_t shadow = model + 0x200;
    memory[shadow + 0xD4] = module + 0x34;
    if (FighterOutline::IsMainFighterModel(shadow, read)) {
        std::cerr << "fighter's shadow inherited its outline\n";
        return 1;
    }
    const auto complete = memory;
    for (const auto& [address, value] : complete) {
        memory = complete;
        memory.erase(address);
        if (address == shadow + 0xD4) continue;
        if (FighterOutline::IsMainFighterModel(model, read)) {
            std::cerr << "incomplete ownership chain was accepted\n";
            return 1;
        }
    }
    memory = complete;
    memory[model + 0xD4] = module + 0x30;
    memory[module + 0x34] = module;
    if (FighterOutline::IsMainFighterModel(model, read)) {
        std::cerr << "unrelated callback was treated as a model-owner callback\n";
        return 1;
    }
    return 0;
}
