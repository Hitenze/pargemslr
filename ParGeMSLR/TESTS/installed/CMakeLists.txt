cmake_minimum_required(VERSION 3.18)
project(use_installed LANGUAGES C)
find_package(ParGeMSLR 2 REQUIRED)
add_executable(use_installed use_installed.c)
target_link_libraries(use_installed PRIVATE ParGeMSLR::pargemslr)
# the same place with every generator
set_target_properties(use_installed PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}>")
