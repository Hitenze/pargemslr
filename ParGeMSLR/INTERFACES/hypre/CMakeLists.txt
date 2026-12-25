# pargemslr_hypre_interface.cpp has the older low-level wrappers
set(pargemslr_hypre_interface_sources
  HYPRE_pargemslr.cpp
  pargemslr_hypre_interface.cpp)

if(PARGEMSLR_ENABLE_CUDA)
  set_source_files_properties(${pargemslr_hypre_interface_sources}
    PROPERTIES LANGUAGE CUDA)
endif()

add_library(pargemslr_hypre_interface STATIC
  ${pargemslr_hypre_interface_sources})
add_library(ParGeMSLR::hypre_interface ALIAS pargemslr_hypre_interface)
target_compile_features(pargemslr_hypre_interface PUBLIC cxx_std_11)
target_compile_definitions(pargemslr_hypre_interface PRIVATE
  NOFEI
  HYPRE_TIMING
  MPICH_SKIP_MPICXX)
target_include_directories(pargemslr_hypre_interface PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(pargemslr_hypre_interface PUBLIC
  ParGeMSLR::pargemslr
  HYPRE::HYPRE)
set_target_properties(pargemslr_hypre_interface PROPERTIES
  EXPORT_NAME hypre_interface
  POSITION_INDEPENDENT_CODE ON)
install(TARGETS pargemslr_hypre_interface EXPORT ParGeMSLRTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES HYPRE_pargemslr.h HYPRE_pargemslr.hpp
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
if(PARGEMSLR_ENABLE_CUDA)
  set_target_properties(pargemslr_hypre_interface PROPERTIES
    CUDA_STANDARD ${PARGEMSLR_CUDA_STANDARD}
    CUDA_STANDARD_REQUIRED ON)
endif()

if(PARGEMSLR_BUILD_TESTS)
  enable_language(C)
  add_executable(example_hypre example_hypre.c)
  target_link_libraries(example_hypre PRIVATE ParGeMSLR::hypre_interface)
  set_target_properties(example_hypre PROPERTIES LINKER_LANGUAGE CXX)
endif()
