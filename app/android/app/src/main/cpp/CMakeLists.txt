cmake_minimum_required(VERSION 3.18)
project(sg_pixels C)

set(CMAKE_C_STANDARD 11)

add_library(sg_pixels SHARED sg_pixels.c)

# Bit-exactness with the Dart code is the point of this library, so:
#  - -ffp-contract=off: no fused multiply-add. Dart rounds every double
#    operation separately; a fused one would round once and differ.
#  - no -ffast-math, no -Ofast.
#  - -O3 whatever the build type: a debug build must not be 20x slower.
target_compile_options(sg_pixels PRIVATE -O3 -ffp-contract=off -fno-fast-math -fvisibility=hidden -Wall)
set_target_properties(sg_pixels PROPERTIES C_VISIBILITY_PRESET hidden)
target_link_libraries(sg_pixels m)
# Android 15 devices with 16 KB pages need 16 KB aligned segments.
target_link_options(sg_pixels PRIVATE -Wl,-z,max-page-size=16384)
