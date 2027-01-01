#pragma once

#include <string>

namespace aurora::gx {
struct ShaderConfig;
struct ShaderInfo;
}
namespace aurora::gfx::outline {
struct ShaderCode {
  std::string vertex;
  std::string fragment;
};
std::string build_geometry();
ShaderCode build_material(const gx::ShaderConfig& config, const gx::ShaderInfo& info);
}
