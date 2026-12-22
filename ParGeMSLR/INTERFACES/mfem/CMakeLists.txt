# needs an MPI build of MFEM with the same hypre, set MFEM_DIR to <prefix>/lib/cmake/mfem
find_package(MFEM CONFIG REQUIRED)
if(NOT MFEM_USE_MPI)
  message(FATAL_ERROR "The ParGeMSLR interface needs an MPI build of MFEM")
endif()

if(TARGET mfem)
  # the tests use it from another directory
  set_target_properties(mfem PROPERTIES IMPORTED_GLOBAL TRUE)
endif()

add_library(pargemslr_mfem INTERFACE)
add_library(ParGeMSLR::mfem_interface ALIAS pargemslr_mfem)
target_compile_features(pargemslr_mfem INTERFACE cxx_std_17)
target_include_directories(pargemslr_mfem INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  ${MFEM_INCLUDE_DIRS})
target_link_libraries(pargemslr_mfem INTERFACE
  ParGeMSLR::hypre_interface
  ${MFEM_LIBRARIES})
set_target_properties(pargemslr_mfem PROPERTIES EXPORT_NAME mfem_interface)
install(TARGETS pargemslr_mfem EXPORT ParGeMSLRTargets)
install(FILES pargemslr_mfem.hpp DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

if(PARGEMSLR_BUILD_TESTS)
  add_executable(example_mfem example_mfem.cpp)
  target_link_libraries(example_mfem PRIVATE ParGeMSLR::mfem_interface)
endif()
