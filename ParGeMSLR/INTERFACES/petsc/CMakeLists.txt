# PETSc is found with pkg-config, set PKG_CONFIG_PATH to $PETSC_DIR/$PETSC_ARCH/lib/pkgconfig
find_package(PkgConfig REQUIRED)
pkg_check_modules(PETSC REQUIRED IMPORTED_TARGET GLOBAL PETSc)

# shared: PETSc can load it with -dll_append
add_library(pargemslr_petsc SHARED pcpargemslr.cpp)
add_library(ParGeMSLR::petsc_interface ALIAS pargemslr_petsc)
target_compile_features(pargemslr_petsc PUBLIC cxx_std_11)
target_include_directories(pargemslr_petsc PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(pargemslr_petsc
  PUBLIC PkgConfig::PETSC MPI::MPI_CXX
  PRIVATE ParGeMSLR::pargemslr)
set_target_properties(pargemslr_petsc PROPERTIES
  EXPORT_NAME petsc_interface
  INSTALL_RPATH_USE_LINK_PATH ON)
install(TARGETS pargemslr_petsc EXPORT ParGeMSLRTargets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES pcpargemslr.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

if(PARGEMSLR_BUILD_TESTS)
  add_executable(example_petsc example_petsc.cpp)
  target_link_libraries(example_petsc PRIVATE ParGeMSLR::petsc_interface)
endif()
