// stb_image (third_party/stb_image, MIT / public domain), JPEG only: Locals Mode's room and the light on it ship as
// JPEGs (a seventh of the PNGs' size; the glass's UVs and its coverage stay PNG, which must be exact). Its own
// translation unit, outside unity batches and the precompiled header, like stb_vorbis.
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wshadow"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#elif defined(_MSC_VER)
#pragma warning(push, 0)
#endif
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_NO_STDIO
#define STBI_NO_LINEAR
#define STBI_NO_HDR
#include "../third_party/stb_image/stb_image.h"
