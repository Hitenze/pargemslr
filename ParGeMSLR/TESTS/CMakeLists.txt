function(pargemslr_add_test_executable target output_dir)
  if(PARGEMSLR_ENABLE_CUDA)
    set_source_files_properties(${ARGN} PROPERTIES LANGUAGE CUDA)
  endif()
  add_executable(${target} ${ARGN})
  target_link_libraries(${target} PRIVATE ParGeMSLR::pargemslr)
  set_target_properties(${target} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/${output_dir}"
    SUFFIX ".ex")
  if(PARGEMSLR_ENABLE_CUDA)
    set_target_properties(${target} PROPERTIES
      CUDA_STANDARD ${PARGEMSLR_CUDA_STANDARD}
      CUDA_STANDARD_REQUIRED ON)
  endif()
endfunction()

pargemslr_add_test_executable(driver_laplacian_gemslr_seq sequential
  sequential/driver_laplacian_gemslr_seq.cpp
  sequential/io.cpp)
pargemslr_add_test_executable(driver_laplacian_gemslrz_seq sequential
  sequential/driver_laplacian_gemslrz_seq.cpp
  sequential/io.cpp)
pargemslr_add_test_executable(driver_gen_gemslr_seq sequential
  sequential/driver_gen_gemslr_seq.cpp
  sequential/io.cpp)
pargemslr_add_test_executable(driver_gen_gemslrz_seq sequential
  sequential/driver_gen_gemslrz_seq.cpp
  sequential/io.cpp)

pargemslr_add_test_executable(driver_laplacian_gemslr_par parallel
  parallel/driver_laplacian_gemslr_par.cpp
  parallel/io_par.cpp)
pargemslr_add_test_executable(driver_laplacian_gemslrz_par parallel
  parallel/driver_laplacian_gemslrz_par.cpp
  parallel/io_par.cpp)
pargemslr_add_test_executable(driver_gen_gemslr_par parallel
  parallel/driver_gen_gemslr_par.cpp
  parallel/io_par.cpp)
pargemslr_add_test_executable(driver_gen_gemslrz_par parallel
  parallel/driver_gen_gemslrz_par.cpp
  parallel/io_par.cpp)

pargemslr_add_test_executable(parallel_vector_setup_check parallel
  parallel_vector_setup_check.cpp)
pargemslr_add_test_executable(vector_norm_check parallel
  vector_norm_check.cpp)
pargemslr_add_test_executable(parallel_matrix_ops_check parallel
  parallel_matrix_ops_check.cpp)
pargemslr_add_test_executable(csr_matvec_check parallel
  csr_matvec_check.cpp)
pargemslr_add_test_executable(column_matching_check parallel
  column_matching_check.cpp)
pargemslr_add_test_executable(ddpq_check parallel
  ddpq_check.cpp)
pargemslr_add_test_executable(ilu_multi_rhs_check parallel
  ilu_multi_rhs_check.cpp)
pargemslr_add_test_executable(parallel_gemslr_block_check parallel
  parallel_gemslr_block_check.cpp)
pargemslr_add_test_executable(parallel_gemslr_setup_check parallel
  parallel_gemslr_setup_check.cpp)
pargemslr_add_test_executable(ilu_setup_check parallel
  ilu_setup_check.cpp)
pargemslr_add_test_executable(ilu_solve_state_check parallel
  ilu_solve_state_check.cpp)
pargemslr_add_test_executable(duplicate_entries_check parallel
  duplicate_entries_check.cpp)
pargemslr_add_test_executable(distributed_csr_check parallel
  distributed_csr_check.cpp)
pargemslr_add_test_executable(parallel_mm_reader_check parallel
  parallel_mm_reader_check.cpp)
pargemslr_add_test_executable(partial_ilut_check parallel
  partial_ilut_check.cpp)
pargemslr_add_test_executable(default_options_check parallel
  default_options_check.cpp)
pargemslr_add_test_executable(copy_move_check parallel
  copy_move_check.cpp)
pargemslr_add_test_executable(gemslr_edge_cases_check parallel
  gemslr_edge_cases_check.cpp)
pargemslr_add_test_executable(repeated_setup_check parallel
  repeated_setup_check.cpp)
pargemslr_add_test_executable(solver_setup_check parallel
  solver_setup_check.cpp)
pargemslr_add_test_executable(sub_communicator_check parallel
  sub_communicator_check.cpp)
pargemslr_add_test_executable(init_mpi_check parallel
  init_mpi_check.cpp)
pargemslr_add_test_executable(failed_setup_check parallel
  failed_setup_check.cpp)
pargemslr_add_test_executable(grid_check parallel
  grid_check.cpp)
pargemslr_add_test_executable(matvec_error_check parallel
  matvec_error_check.cpp)
pargemslr_add_test_executable(last_level_check parallel
  last_level_check.cpp)
pargemslr_add_test_executable(dense_size_check parallel
  dense_size_check.cpp)
pargemslr_add_test_executable(bad_files_check parallel
  bad_files_check.cpp)
pargemslr_add_test_executable(graph_partition_check parallel
  graph_partition_check.cpp)
pargemslr_add_test_executable(sequential_gemslr_check sequential
  sequential_gemslr_check.cpp)

pargemslr_add_test_executable(inputs_seq_check sequential
  inputs_check.cpp
  sequential/io.cpp)
pargemslr_add_test_executable(inputs_par_check parallel
  inputs_check.cpp
  parallel/io_par.cpp)

pargemslr_add_test_executable(pargemslr_c_check interface
  interface/pargemslr_c_check.cpp)

if(PARGEMSLR_ENABLE_HYPRE OR PARGEMSLR_ENABLE_PETSC)
  # reference solution for the interface tests
  add_library(pargemslr_native_solve STATIC
    interface/native_solve.cpp
    parallel/io_par.cpp)
  if(PARGEMSLR_ENABLE_CUDA)
    set_source_files_properties(interface/native_solve.cpp PROPERTIES LANGUAGE CUDA)
  endif()
  target_link_libraries(pargemslr_native_solve PUBLIC ParGeMSLR::pargemslr)
endif()

if(PARGEMSLR_ENABLE_HYPRE)
  add_subdirectory(hypre)
  pargemslr_add_test_executable(hypre_check interface interface/hypre_check.cpp)
  target_link_libraries(hypre_check PRIVATE
    pargemslr_native_solve ParGeMSLR::hypre_interface)
  pargemslr_add_test_executable(inputs_hypre_check hypre
    inputs_check.cpp)
  target_link_libraries(inputs_hypre_check PRIVATE ParGeMSLR::hypre_interface)
endif()

if(PARGEMSLR_ENABLE_MFEM)
  pargemslr_add_test_executable(mfem_check interface interface/mfem_check.cpp)
  target_link_libraries(mfem_check PRIVATE
    pargemslr_native_solve ParGeMSLR::mfem_interface)
endif()

if(PARGEMSLR_ENABLE_PETSC)
  pargemslr_add_test_executable(petsc_check interface interface/petsc_check.cpp)
  target_link_libraries(petsc_check PRIVATE
    pargemslr_native_solve ParGeMSLR::petsc_interface)
  # a PETSc program that does not know ParGeMSLR
  pargemslr_add_test_executable(petsc_plugin_check interface interface/petsc_plugin_check.cpp)
  target_link_libraries(petsc_plugin_check PRIVATE PkgConfig::PETSC MPI::MPI_CXX)
endif()

if(BUILD_TESTING)
  set(pargemslr_test_runtime_dir "${CMAKE_CURRENT_BINARY_DIR}/runtime")
  file(MAKE_DIRECTORY "${pargemslr_test_runtime_dir}/sequential")
  file(WRITE "${pargemslr_test_runtime_dir}/sequential/lapfile_real"
    "1\n16 16 16 0.0 0.01 -0.01 0.0\n")
  file(WRITE "${pargemslr_test_runtime_dir}/parallel_lapfile_real"
    "1\n16 16 16 0.0 0.01 -0.01 0.0\n")

  function(pargemslr_add_mpi_test name ranks target)
    add_test(NAME ${name}
      COMMAND
        ${MPIEXEC_EXECUTABLE}
        ${MPIEXEC_NUMPROC_FLAG} ${ranks}
        ${MPIEXEC_PREFLAGS}
        $<TARGET_FILE:${target}>
        ${MPIEXEC_POSTFLAGS}
        ${ARGN})
    set_tests_properties(${name} PROPERTIES
      ENVIRONMENT
        "OMP_NUM_THREADS=1;OMP_DYNAMIC=FALSE;MKL_DYNAMIC=FALSE;MKL_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1"
      PROCESSORS ${ranks}
      TIMEOUT 300)
  endfunction()

  function(pargemslr_add_solver_test name ranks threads target working_dir)
    if(PARGEMSLR_ENABLE_OPENMP)
      set(expected_openmp_threads ${threads})
    else()
      set(expected_openmp_threads 0)
    endif()
    math(EXPR processors "${ranks} * ${threads}")
    add_test(NAME ${name}
      COMMAND
        "${CMAKE_CURRENT_SOURCE_DIR}/check_solver_output.sh"
        "${name}" 1e-10 1e-10 1e-12 100 ${expected_openmp_threads} --
        ${MPIEXEC_EXECUTABLE}
        ${MPIEXEC_NUMPROC_FLAG} ${ranks}
        ${MPIEXEC_PREFLAGS}
        $<TARGET_FILE:${target}>
        ${MPIEXEC_POSTFLAGS}
        ${ARGN})
    set_tests_properties(${name} PROPERTIES
      ENVIRONMENT
        "OMP_NUM_THREADS=${threads};OMP_DYNAMIC=FALSE;MKL_DYNAMIC=FALSE;MKL_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1"
      PROCESSORS ${processors}
      TIMEOUT 300
      WORKING_DIRECTORY "${working_dir}")
  endfunction()

  pargemslr_add_mpi_test(parallel_vector_setup 2 parallel_vector_setup_check)
  pargemslr_add_mpi_test(vector_norm_r1 1 vector_norm_check)
  pargemslr_add_mpi_test(vector_norm_r3 3 vector_norm_check)
  pargemslr_add_mpi_test(parallel_matrix_ops 2 parallel_matrix_ops_check)
  pargemslr_add_mpi_test(csr_matvec 1 csr_matvec_check)
  pargemslr_add_mpi_test(column_matching_r1 1 column_matching_check)
  pargemslr_add_mpi_test(column_matching_r4 4 column_matching_check)
  pargemslr_add_mpi_test(ddpq_r1 1 ddpq_check)
  pargemslr_add_mpi_test(ddpq_r4 4 ddpq_check)
  pargemslr_add_mpi_test(ilu_multi_rhs 1 ilu_multi_rhs_check)
  pargemslr_add_mpi_test(parallel_gemslr_block_r1 1 parallel_gemslr_block_check)
  pargemslr_add_mpi_test(parallel_gemslr_block_r4 4 parallel_gemslr_block_check)
  pargemslr_add_mpi_test(parallel_gemslr_setup 2 parallel_gemslr_setup_check)
  pargemslr_add_mpi_test(ilu_setup 1 ilu_setup_check)
  pargemslr_add_mpi_test(ilu_solve_state 1 ilu_solve_state_check)
  pargemslr_add_mpi_test(duplicate_entries 1 duplicate_entries_check)
  pargemslr_add_mpi_test(distributed_csr_r1 1 distributed_csr_check)
  pargemslr_add_mpi_test(distributed_csr_r4 4 distributed_csr_check)
  pargemslr_add_mpi_test(parallel_mm_reader_r1 1 parallel_mm_reader_check)
  pargemslr_add_mpi_test(parallel_mm_reader_r4 4 parallel_mm_reader_check)
  pargemslr_add_mpi_test(partial_ilut 1 partial_ilut_check)
  pargemslr_add_mpi_test(default_options_r1 1 default_options_check)
  pargemslr_add_mpi_test(default_options_r3 3 default_options_check)
  pargemslr_add_mpi_test(copy_move_r1 1 copy_move_check)
  pargemslr_add_mpi_test(copy_move_r3 3 copy_move_check)
  pargemslr_add_mpi_test(gemslr_edge_cases_r1 1 gemslr_edge_cases_check)
  pargemslr_add_mpi_test(gemslr_edge_cases_r3 3 gemslr_edge_cases_check)
  pargemslr_add_mpi_test(gemslr_edge_cases_r4 4 gemslr_edge_cases_check)
  pargemslr_add_mpi_test(repeated_setup_r1 1 repeated_setup_check)
  pargemslr_add_mpi_test(repeated_setup_r4 4 repeated_setup_check)
  pargemslr_add_mpi_test(solver_setup_r1 1 solver_setup_check)
  pargemslr_add_mpi_test(solver_setup_r3 3 solver_setup_check)
  pargemslr_add_mpi_test(sub_communicator_r3 3 sub_communicator_check)
  pargemslr_add_mpi_test(sub_communicator_r4 4 sub_communicator_check)
  pargemslr_add_mpi_test(init_mpi_r2 2 init_mpi_check)
  pargemslr_add_mpi_test(grid_r1 1 grid_check)
  pargemslr_add_mpi_test(grid_r4 4 grid_check)
  pargemslr_add_mpi_test(matvec_error_r1 1 matvec_error_check)
  pargemslr_add_mpi_test(matvec_error_r3 3 matvec_error_check)
  pargemslr_add_mpi_test(last_level_r1 1 last_level_check)
  pargemslr_add_mpi_test(last_level_r2 2 last_level_check)
  pargemslr_add_mpi_test(last_level_r4 4 last_level_check)
  foreach(ranks IN ITEMS 1 3 4)
    pargemslr_add_mpi_test(graph_partition_r${ranks} ${ranks} graph_partition_check)
  endforeach()
  pargemslr_add_mpi_test(sequential_gemslr 1 sequential_gemslr_check)

  if(NOT PARGEMSLR_ENABLE_DEBUG_CHECKS)
    function(pargemslr_add_driver_error_test name ranks target dir)
      add_test(NAME ${name}
        COMMAND
          "${CMAKE_CURRENT_SOURCE_DIR}/check_driver_errors.sh"
          "${CMAKE_CURRENT_SOURCE_DIR}/${dir}/inputs"
          "${CMAKE_CURRENT_SOURCE_DIR}/${dir}/Matrices/gr_30_30.mtx" --
          ${MPIEXEC_EXECUTABLE}
          ${MPIEXEC_NUMPROC_FLAG} ${ranks}
          ${MPIEXEC_PREFLAGS}
          $<TARGET_FILE:${target}>
          ${MPIEXEC_POSTFLAGS})
      set_tests_properties(${name} PROPERTIES
        ENVIRONMENT "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1"
        PROCESSORS ${ranks}
        TIMEOUT 300)
    endfunction()

    pargemslr_add_driver_error_test(driver_errors_seq 1 driver_gen_gemslr_seq sequential)
    pargemslr_add_driver_error_test(driver_errors_seqz 1 driver_gen_gemslrz_seq sequential)
    pargemslr_add_driver_error_test(driver_errors_par_r1 1 driver_gen_gemslr_par parallel)
    pargemslr_add_driver_error_test(driver_errors_par_r3 3 driver_gen_gemslr_par parallel)
    pargemslr_add_driver_error_test(driver_errors_parz_r2 2 driver_gen_gemslrz_par parallel)
  endif()

  foreach(driver IN ITEMS gen_gemslr gen_gemslrz laplacian_gemslr laplacian_gemslrz)
    add_test(NAME driver_inputs_${driver}
      COMMAND
        "${CMAKE_CURRENT_SOURCE_DIR}/check_driver_inputs.sh"
        "${CMAKE_CURRENT_SOURCE_DIR}/parallel/inputs"
        "${CMAKE_CURRENT_SOURCE_DIR}/parallel/Matrices/gr_30_30.mtx" --
        ${MPIEXEC_EXECUTABLE}
        ${MPIEXEC_NUMPROC_FLAG} 3
        ${MPIEXEC_PREFLAGS}
        $<TARGET_FILE:driver_${driver}_par>)
    set_tests_properties(driver_inputs_${driver} PROPERTIES
      ENVIRONMENT "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1"
      PROCESSORS 3
      TIMEOUT 300)
  endforeach()

  # two ranks fit the grid of ranks in inputs, three do not
  foreach(driver IN ITEMS laplacian_gemslr laplacian_gemslrz)
    foreach(ranks IN ITEMS 2 3)
      add_test(NAME rand_perturb_${driver}_r${ranks}
        COMMAND
          "${CMAKE_CURRENT_SOURCE_DIR}/check_rand_perturb.sh"
          "${CMAKE_CURRENT_SOURCE_DIR}/parallel/inputs" --
          ${MPIEXEC_EXECUTABLE}
          ${MPIEXEC_NUMPROC_FLAG} ${ranks}
          ${MPIEXEC_PREFLAGS}
          $<TARGET_FILE:driver_${driver}_par>)
      set_tests_properties(rand_perturb_${driver}_r${ranks} PROPERTIES
        ENVIRONMENT "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1"
        PROCESSORS ${ranks}
        TIMEOUT 300)
    endforeach()
  endforeach()

  pargemslr_add_mpi_test(inputs_seq 1 inputs_seq_check
    "${CMAKE_CURRENT_SOURCE_DIR}/sequential/inputs"
    "${CMAKE_CURRENT_SOURCE_DIR}/sequential/inputs_ilut")
  pargemslr_add_mpi_test(inputs_par 1 inputs_par_check
    "${CMAKE_CURRENT_SOURCE_DIR}/parallel/inputs"
    "${CMAKE_CURRENT_SOURCE_DIR}/parallel/inputs_bj_ilu")
  if(PARGEMSLR_ENABLE_HYPRE)
    pargemslr_add_mpi_test(inputs_hypre 1 inputs_hypre_check
      "${CMAKE_CURRENT_SOURCE_DIR}/hypre/inputs")
  endif()

  foreach(ranks IN ITEMS 1 2 4)
    pargemslr_add_mpi_test(pargemslr_c_r${ranks} ${ranks} pargemslr_c_check
      "${CMAKE_CURRENT_SOURCE_DIR}/parallel/inputs"
      "${CMAKE_CURRENT_SOURCE_DIR}/hypre/inputs")
    # the runs with 1, 2 and 4 ranks write the same files
    set_tests_properties(pargemslr_c_r${ranks} PROPERTIES RESOURCE_LOCK pargemslr_c_check)
    if(PARGEMSLR_ENABLE_HYPRE)
      pargemslr_add_mpi_test(hypre_interface_r${ranks} ${ranks} hypre_check
        "${CMAKE_CURRENT_SOURCE_DIR}/parallel/inputs"
        "${CMAKE_CURRENT_SOURCE_DIR}/parallel/inputs_bj_ilu")
      pargemslr_add_mpi_test(example_hypre_r${ranks} ${ranks} example_hypre 20
        "${CMAKE_CURRENT_SOURCE_DIR}/parallel/inputs")
    endif()
    if(PARGEMSLR_ENABLE_MFEM)
      pargemslr_add_mpi_test(mfem_interface_r${ranks} ${ranks} mfem_check
        "${CMAKE_CURRENT_SOURCE_DIR}/parallel/inputs"
        "${CMAKE_CURRENT_SOURCE_DIR}/parallel/inputs_bj_ilu")
      pargemslr_add_mpi_test(example_mfem_r${ranks} ${ranks} example_mfem -n 10 -p 2 -i
        "${CMAKE_CURRENT_SOURCE_DIR}/parallel/inputs")
    endif()
    if(PARGEMSLR_ENABLE_PETSC)
      pargemslr_add_mpi_test(petsc_interface_r${ranks} ${ranks} petsc_check
        "${CMAKE_CURRENT_SOURCE_DIR}/parallel/inputs"
        "${CMAKE_CURRENT_SOURCE_DIR}/parallel/inputs_bj_ilu")
      # All rank counts write and remove petsc_check_view.txt in the same directory.
      set_tests_properties(petsc_interface_r${ranks} PROPERTIES RESOURCE_LOCK petsc_check_view)
      pargemslr_add_mpi_test(petsc_plugin_r${ranks} ${ranks} petsc_plugin_check
        -dll_append $<TARGET_FILE:pargemslr_petsc>
        -ksp_type fgmres -pc_type pargemslr -pc_pargemslr_global_precond GEMSLR
        -pc_pargemslr_use_global_partition 1 -pc_pargemslr_ilu_droptol 1e-3)
      pargemslr_add_mpi_test(example_petsc_r${ranks} ${ranks} example_petsc -n 20
        -ksp_error_if_not_converged)
    endif()
  endforeach()

  # the other builds need the paths of more libraries, absolute install directories and .. leave the prefix
  if(NOT (PARGEMSLR_ENABLE_MKL OR PARGEMSLR_ENABLE_CUDA OR PARGEMSLR_ENABLE_PARMETIS OR
          PARGEMSLR_ENABLE_HYPRE OR PARGEMSLR_ENABLE_PETSC OR
          IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}" OR IS_ABSOLUTE "${CMAKE_INSTALL_INCLUDEDIR}" OR
          "/${CMAKE_INSTALL_LIBDIR}/" MATCHES "/[.][.]/" OR
          "/${CMAKE_INSTALL_INCLUDEDIR}/" MATCHES "/[.][.]/"))
    add_test(NAME installed_package
      COMMAND
        "${CMAKE_CURRENT_SOURCE_DIR}/check_installed_package.sh"
        "${CMAKE_COMMAND}" "${PROJECT_BINARY_DIR}" "$<CONFIG>"
        -G "${CMAKE_GENERATOR}"
        "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
        "-DCMAKE_CXX_FLAGS=${CMAKE_CXX_FLAGS}"
        "-DCMAKE_PREFIX_PATH=${CMAKE_PREFIX_PATH}"
        "-DMPI_CXX_COMPILER=${MPI_CXX_COMPILER}"
        "-DMPIEXEC_EXECUTABLE=${MPIEXEC_EXECUTABLE}"
        "-DOpenMP_ROOT=${OpenMP_ROOT}" --
        ${MPIEXEC_EXECUTABLE}
        ${MPIEXEC_NUMPROC_FLAG} 2
        ${MPIEXEC_PREFLAGS})
    set_tests_properties(installed_package PROPERTIES
      ENVIRONMENT "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1"
      PROCESSORS 2
      TIMEOUT 300)
  endif()

  if(NOT PARGEMSLR_ENABLE_DEBUG_CHECKS)
    pargemslr_add_mpi_test(parallel_gemslr_release_errors 2
      parallel_gemslr_setup_check --setup-error-only)
    pargemslr_add_mpi_test(failed_setup_r1 1 failed_setup_check)
    pargemslr_add_mpi_test(failed_setup_r3 3 failed_setup_check)
    pargemslr_add_mpi_test(dense_size_r1 1 dense_size_check)
    pargemslr_add_mpi_test(dense_size_r3 3 dense_size_check)
    pargemslr_add_mpi_test(bad_files_r1 1 bad_files_check)
    pargemslr_add_mpi_test(bad_files_r3 3 bad_files_check)
  endif()

  pargemslr_add_solver_test(sequential_cpu_laplacian 1 1
    driver_laplacian_gemslr_seq
    "${pargemslr_test_runtime_dir}/sequential"
    -fromfile "${CMAKE_CURRENT_SOURCE_DIR}/sequential/inputs"
    -solone -maxits 100 -kdim 40 -tol 1e-10 -nthreads 1)

  foreach(ranks IN ITEMS 1 2 4)
    pargemslr_add_solver_test(parallel_cpu_laplacian_r${ranks} ${ranks} 1
      driver_laplacian_gemslr_par
      "${pargemslr_test_runtime_dir}"
      -lapfile "${pargemslr_test_runtime_dir}/parallel_lapfile_real"
      -fromfile "${CMAKE_CURRENT_SOURCE_DIR}/parallel/inputs"
      -solone -maxits 100 -kdim 40 -tol 1e-10 -nthreads 1)
  endforeach()

  if(PARGEMSLR_ENABLE_OPENMP)
    pargemslr_add_solver_test(sequential_cpu_laplacian_t2 1 2
      driver_laplacian_gemslr_seq
      "${pargemslr_test_runtime_dir}/sequential"
      -fromfile "${CMAKE_CURRENT_SOURCE_DIR}/sequential/inputs"
      -solone -maxits 100 -kdim 40 -tol 1e-10 -nthreads 2)

    foreach(threads IN ITEMS 2 4)
      pargemslr_add_solver_test(parallel_cpu_laplacian_r2_t${threads} 2 ${threads}
        driver_laplacian_gemslr_par
        "${pargemslr_test_runtime_dir}"
        -lapfile "${pargemslr_test_runtime_dir}/parallel_lapfile_real"
        -fromfile "${CMAKE_CURRENT_SOURCE_DIR}/parallel/inputs"
        -solone -maxits 100 -kdim 40 -tol 1e-10 -nthreads ${threads})
    endforeach()
  endif()

  # each case is ranks x threads, compared with the first one
  function(pargemslr_add_compare_test name target working_dir processors cases)
    add_test(NAME ${name}
      COMMAND
        "${CMAKE_CURRENT_SOURCE_DIR}/compare_solutions.sh"
        "${name}" "${cases}" --
        ${MPIEXEC_EXECUTABLE}
        ${MPIEXEC_NUMPROC_FLAG} @RANKS@
        ${MPIEXEC_PREFLAGS}
        $<TARGET_FILE:${target}>
        ${MPIEXEC_POSTFLAGS}
        ${ARGN}
        -solone -maxits 100 -kdim 40 -tol 1e-12 -nthreads @THREADS@)
    set_tests_properties(${name} PROPERTIES
      ENVIRONMENT
        "OMP_DYNAMIC=FALSE;MKL_DYNAMIC=FALSE;MKL_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1"
      PROCESSORS ${processors}
      TIMEOUT 600
      WORKING_DIRECTORY "${working_dir}")
  endfunction()

  set(pargemslr_sequential_cases "1x1 1x1")
  set(pargemslr_parallel_cases "1x1 1x1 2x1 2x1 4x1 4x1")
  if(PARGEMSLR_ENABLE_OPENMP)
    string(APPEND pargemslr_sequential_cases " 1x2 1x2")
    string(APPEND pargemslr_parallel_cases " 2x2 2x2")
  endif()
  pargemslr_add_compare_test(sequential_compare_solutions
    driver_laplacian_gemslr_seq
    "${pargemslr_test_runtime_dir}/sequential" 2 "${pargemslr_sequential_cases}"
    -fromfile "${CMAKE_CURRENT_SOURCE_DIR}/sequential/inputs")
  pargemslr_add_compare_test(parallel_compare_solutions
    driver_laplacian_gemslr_par
    "${pargemslr_test_runtime_dir}" 4 "${pargemslr_parallel_cases}"
    -lapfile "${pargemslr_test_runtime_dir}/parallel_lapfile_real"
    -fromfile "${CMAKE_CURRENT_SOURCE_DIR}/parallel/inputs")

  if(PARGEMSLR_ENABLE_CUDA)
    pargemslr_add_mpi_test(parallel_gemslr_setup_cuda 2
      parallel_gemslr_setup_check --device)
    pargemslr_add_solver_test(parallel_cuda_laplacian_r2 2 1
      driver_laplacian_gemslr_par
      "${pargemslr_test_runtime_dir}"
      -gpu
      -lapfile "${pargemslr_test_runtime_dir}/parallel_lapfile_real"
      -fromfile "${CMAKE_CURRENT_SOURCE_DIR}/parallel/inputs"
      -solone -maxits 100 -kdim 40 -tol 1e-10 -nthreads 1)
    pargemslr_add_compare_test(parallel_cuda_compare_solutions
      driver_laplacian_gemslr_par
      "${pargemslr_test_runtime_dir}" 2 "1x1 2x1g 2x1g"
      -lapfile "${pargemslr_test_runtime_dir}/parallel_lapfile_real"
      -fromfile "${CMAKE_CURRENT_SOURCE_DIR}/parallel/inputs")
  endif()
endif()
