/**
 * @file example_mfem.cpp
 * @brief Convection-diffusion problem on the unit cube with MFEM and GeMSLR.
 * @details mpiexec -n 4 ./example_mfem -n 16 -p 1 -i ../../TESTS/parallel/inputs
 */

#include "pargemslr_mfem.hpp"

using namespace mfem;

int main(int argc, char **argv)
{
   Mpi::Init(argc, argv);
   Hypre::Init();

   int         n = 12, order = 1;
   const char *inputs = "";
   OptionsParser args(argc, argv);
   args.AddOption(&n, "-n", "--elements", "Elements in each direction.");
   args.AddOption(&order, "-p", "--order", "Polynomial order.");
   args.AddOption(&inputs, "-i", "--inputs", "ParGeMSLR options in the format of TESTS/parallel/inputs.");
   args.Parse();
   if(!args.Good())
   {
      if(Mpi::Root()) { args.PrintUsage(std::cout); }
      return 1;
   }

   /* -div(grad(u)) + w . grad(u) = 1, u = 0 on the boundary. Split the elements evenly, this needs no METIS. */
   Mesh serial_mesh = Mesh::MakeCartesian3D(n, n, n, Element::HEXAHEDRON);
   Array<int> partition(serial_mesh.GetNE());
   for(int i = 0 ; i < partition.Size() ; i ++)
   {
      partition[i] = (int)((long long)i * Mpi::WorldSize() / partition.Size());
   }
   ParMesh mesh(MPI_COMM_WORLD, serial_mesh, partition.GetData());
   H1_FECollection       fec(order, 3);
   ParFiniteElementSpace space(&mesh, &fec);

   Array<int> boundary(mesh.bdr_attributes.Max()), fixed_dofs;
   boundary = 1;
   space.GetEssentialTrueDofs(boundary, fixed_dofs);

   ConstantCoefficient one(1.0);
   Vector wind(3);
   wind = 10.0;
   VectorConstantCoefficient wind_coefficient(wind);

   ParLinearForm b(&space);
   b.AddDomainIntegrator(new DomainLFIntegrator(one));
   b.Assemble();
   ParBilinearForm a(&space);
   a.AddDomainIntegrator(new DiffusionIntegrator(one));
   a.AddDomainIntegrator(new ConvectionIntegrator(wind_coefficient));
   a.Assemble();

   ParGridFunction u(&space);
   u = 0.0;
   HypreParMatrix A;
   Vector         B, X;
   a.FormLinearSystem(fixed_dofs, u, b, A, X, B);

   pargemslr::MfemPreconditioner precond;
   if(*inputs)
   {
      precond.SetOptionsFromFile(inputs);
      precond.SetOption("print_level", "0");
   }
   else
   {
      precond.SetOption("ilu_droptol", 1e-3);
   }

   FGMRESSolver solver(MPI_COMM_WORLD);
   solver.SetRelTol(1e-8);
   solver.SetMaxIter(500);
   solver.SetKDim(50);
   solver.SetPrintLevel(IterativeSolver::PrintLevel().Warnings().Summary());
   solver.SetPreconditioner(precond);
   solver.SetOperator(A);
   solver.Mult(B, X);

   const double fill = precond.GetFill();
   if(Mpi::Root())
   {
      std::cout << "Unknowns " << A.GetGlobalNumRows() << ", iterations " << solver.GetNumIterations()
                << ", fill " << fill << std::endl;
   }
   a.RecoverFEMSolution(X, b, u);
   return solver.GetConverged() ? 0 : 1;
}
