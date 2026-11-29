#pragma once
#include "generator.h"

namespace xq {
// Run the explicitly selected 18.2 executable in an empty workspace. Verify
// its complete output before publishing it to the current working directory.
// Throws on process, container, or I/O failure.
size_t generate_reference(const char* executable,
                          const std::vector<MaterialSignature>& targets,
                          const GenConfig& cfg);
}
