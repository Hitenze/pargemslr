/**
 * @file ddpq.cpp
 * @brief The ddPQ ordering, see ddpq.hpp. Ported from SchurILU, same order for the same input.
 */

#include <algorithm>
#include "ddpq.hpp"

namespace pargemslr
{
   int DdpqOrder( int n, const int *A_i, const int *A_j, const double *A_abs, double tol, std::vector<int> &P, std::vector<int> &Q)
   {
      int                  i, k, nB = 0;
      double               wmax = 0.0;
      std::vector<double>  weight(n, 0.0), score;
      std::vector<int>     jbest(n, -1), cand;
      
      for(i = 0 ; i < n ; i ++)
      {
         double amax = 0.0, asum = 0.0;
         for(k = A_i[i] ; k < A_i[i+1] ; k ++)
         {
            asum += A_abs[k];
            if(A_abs[k] > amax)
            {
               amax = A_abs[k];
               jbest[i] = A_j[k];
            }
         }
         if(jbest[i] >= 0)
         {
            weight[i] = amax / asum;
            wmax = std::max(wmax, weight[i]);
         }
      }
      
      for(i = 0 ; i < n ; i ++)
      {
         if(jbest[i] >= 0 && weight[i] >= wmax * tol)
         {
            cand.push_back(i);
         }
      }
      for(i = 0 ; i < n ; i ++)
      {
         weight[i] /= std::max(A_i[i+1] - A_i[i], 1);
      }
      std::stable_sort(cand.begin(), cand.end(), [&](int a, int b){ return weight[a] > weight[b]; });
      
      /* Q[j]: position of an accepted column, -1 free, -2 never in the leading block */
      P.assign(n, -1);
      Q.assign(n, -1);
      for(int row : cand)
      {
         if(Q[jbest[row]] != -1)
         {
            continue;
         }
         
         /* what is left of the pivot after the entries in the accepted columns, and the number of the others */
         double rest = 0.0;
         int    nother = A_i[row+1] - A_i[row] - 1;
         for(k = A_i[row] ; k < A_i[row+1] ; k ++)
         {
            rest = std::max(rest, A_abs[k]);
         }
         for(k = A_i[row] ; k < A_i[row+1] ; k ++)
         {
            if(Q[A_j[k]] >= 0)
            {
               rest -= A_abs[k];
               nother --;
            }
            else if(Q[A_j[k]] == -2)
            {
               nother --;
            }
         }
         if(rest < 0.0)
         {
            continue;
         }
         
         P[row] = nB;
         Q[jbest[row]] = nB;
         nB ++;
         
         /* keep the columns with large entries out of the leading block */
         for(k = A_i[row] ; k < A_i[row+1] ; k ++)
         {
            if(Q[A_j[k]] == -1)
            {
               if((double)nother * A_abs[k] > rest)
               {
                  Q[A_j[k]] = -2;
               }
               else
               {
                  rest -= A_abs[k];
               }
               nother --;
            }
         }
      }
      
      /* the other rows and columns follow in their own order */
      int prow = nB, pcol = nB;
      for(i = 0 ; i < n ; i ++)
      {
         if(P[i] < 0)
         {
            P[i] = prow ++;
         }
         if(Q[i] < 0)
         {
            Q[i] = pcol ++;
         }
      }
      
      return nB;
   }
}
