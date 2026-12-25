/**
 * @file inputs_check.cpp
 * @brief The readers of the inputs files: the supernodal ILU line, wrong lines and short files.
 */

#include "pargemslr.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace pargemslr;

int read_inputs_from_file(const char *filename, double *params);

static int CheckLine(const char *filename, const std::string &name, double option, double droptol, double ratio, double fallback, int expected_err = PARGEMSLR_SUCCESS)
{
   double params[PARGEMSLR_IO_SIZE];
   PargemslrSetDefaultParameterArray(params);
   const int    err = read_inputs_from_file(filename, params);
   const double expected[4] = {option, droptol, ratio, fallback};
   const int    slots[4][2] = {
      {PARGEMSLR_IO_ILU_SUPERNODAL_OPTION_GLOBAL, PARGEMSLR_IO_ILU_SUPERNODAL_OPTION_LOCAL},
      {PARGEMSLR_IO_ILU_SUPERNODAL_DROPTOL_GLOBAL, PARGEMSLR_IO_ILU_SUPERNODAL_DROPTOL_LOCAL},
      {PARGEMSLR_IO_ILU_SUPERNODAL_FILL_RATIO_GLOBAL, PARGEMSLR_IO_ILU_SUPERNODAL_FILL_RATIO_LOCAL},
      {PARGEMSLR_IO_ILU_SUPERNODAL_FALLBACK_GLOBAL, PARGEMSLR_IO_ILU_SUPERNODAL_FALLBACK_LOCAL}};
   bool ok = err == expected_err;
   for(int i = 0 ; i < 4 ; i ++)
   {
      ok = ok && params[slots[i][0]] == expected[i] && params[slots[i][1]] == expected[i];
   }
   if(!ok)
   {
      fprintf(stderr, "FAILED: %s\n", name.c_str());
   }
   return ok ? 0 : 1;
}

/* the file with another last line */
static int WriteCopy(const std::string &name, const std::vector<std::string> &lines, const std::string &last)
{
   FILE *file = fopen(name.c_str(), "w");
   if(!file)
   {
      return 1;
   }
   for(size_t j = 0 ; j + 1 < lines.size() ; j ++)
   {
      fputs(lines[j].c_str(), file);
   }
   fputs(last.c_str(), file);
   fclose(file);
   return 0;
}

/* a line without a value is an error with its own number, a file that ends early is not */
static int CheckLines(const std::string &name, const std::vector<std::string> &lines)
{
   int failed = 0;
   double params[PARGEMSLR_IO_SIZE];
   for(size_t k = 0 ; k + 1 < lines.size() ; k ++)
   {
      const char *wrong[] = {"wrong\n", "\n", "% comment\n"};
      for(int i = 0 ; i < 3 ; i ++)
      {
         std::vector<std::string> copy = lines;
         copy[k] = wrong[i];
         failed += WriteCopy(name, copy, lines.back());
         PargemslrSetDefaultParameterArray(params);
         FILE *file = tmpfile();
         if(!file)
         {
            return failed + 1;
         }
         pargemslr_global::_out_file = file;
         const int err = read_inputs_from_file(name.c_str(), params);
         pargemslr_global::_out_file = stdout;

         char message[1024] = "";
         rewind(file);
         if(!fgets(message, sizeof(message), file))
         {
            message[0] = 0;
         }
         fclose(file);
         if(err != PARGEMSLR_ERROR_IO_ERROR || message != "Error in inputs format at line " + std::to_string(k+1) + ".\n")
         {
            fprintf(stderr, "FAILED: line %d, error %d, %s\n", (int)k+1, err, message);
            failed ++;
         }
      }
      for(const char *end : {"", "\n", "  \r\n\n "})
      {
         failed += WriteCopy(name, std::vector<std::string>(lines.begin(), lines.begin()+k+1), end);
         if(read_inputs_from_file(name.c_str(), params) != PARGEMSLR_SUCCESS)
         {
            fprintf(stderr, "FAILED: file with %d lines\n", (int)k);
            failed ++;
         }
      }
   }
   return failed;
}

int main(int argc, char **argv)
{
   MPI_Init(&argc, &argv);
   int failed = argc < 2;
   for(int k = 1 ; k < argc ; k ++)
   {
      /* the file as it is keeps the library defaults */
      failed += CheckLine(argv[k], argv[k], -1, -1, -1, -1);

      std::vector<std::string> lines;
      char buffer[1024];
      FILE *file = fopen(argv[k], "r");
      while(file && fgets(buffer, sizeof(buffer), file))
      {
         lines.push_back(buffer);
      }
      if(file) { fclose(file); }
      if(lines.empty())
      {
         failed ++;
         continue;
      }

      const double a = kIluSupernodalAuto, n = kIluSupernodalNever;
      const std::string label = "  " + std::to_string(lines.size()) + ". ilu_supernodal = 1 2 3\n";
      const struct { std::string line; double values[4]; } cases[] = {
         {"AUTO" + label, {a, -1, -1, -1}}, {"AUTO 1e-5" + label, {a, 1e-5, -1, -1}},
         {"AUTO 1e-5 0.5" + label, {a, 1e-5, 0.5, -1}}, {" AUTO\t1e-5 0.5 1" + label, {a, 1e-5, 0.5, 1}},
         {"NEVER -1 -1 0" + label, {n, -1, -1, 0}}, {"NEVER 1e-5 0.5 1\n", {n, 1e-5, 0.5, 1}}, {"NEVER", {n, -1, -1, -1}},
         {"", {-1, -1, -1, -1}}, {"\n", {-1, -1, -1, -1}}, {"tuned for the 2023 runs\n0.5 AUTO\n", {-1, -1, -1, -1}},
         {"# 1e-3 was too slow", {-1, -1, -1, -1}}};
      const std::string copy = std::string(argv[0]) + ".inputs";
      for(size_t i = 0 ; i < sizeof(cases)/sizeof(cases[0]) ; i ++)
      {
         failed += WriteCopy(copy, lines, cases[i].line);
         const double *v = cases[i].values;
         failed += CheckLine(copy.c_str(), cases[i].line, v[0], v[1], v[2], v[3]);
      }
      /* a wrong word in the option line is an error */
      failed += WriteCopy(copy, lines, "ATUO 1e-5" + label);
      failed += CheckLine(copy.c_str(), "ATUO 1e-5" + label, -1, -1, -1, -1, PARGEMSLR_ERROR_IO_ERROR);
      failed += CheckLines(copy, lines);
      remove(copy.c_str());
   }
   printf("%s\n", failed ? "inputs checks failed" : "inputs checks passed");
   MPI_Finalize();
   return failed != 0;
}
