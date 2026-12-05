# Shared by both backends: the C-ABI thunks compiled code calls, and the Backend interface.
poyo_library(poyo_backend_common SOURCES
  thunks.cpp
DEPS poyo_ir poyo_interp poyo_isa poyo_mem)
