cmake_minimum_required(VERSION 3.18)
project(use_installed LANGUAGES C)
# only the package in ParGeMSLR_DIR
find_package(ParGeMSLR 2 REQUIRED NO_DEFAULT_PATH)
find_package(MPI REQUIRED COMPONENTS C)
add_executable(use_installed use_installed.c)
target_link_libraries(use_installed PRIVATE ParGeMSLR::pargemslr MPI::MPI_C)
# the same place with every generator
set_target_properties(use_installed PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}>")
