#include <stdio.h>
#include <omp.h>
int thdLim =1024;
//__attribute__((amdgpu_flat_work_group_size(1024, 1024))) 
int main()
{
  int numTeams=128;
  int N = 12;
  int NN = 1024;
  int lims[N] , threads[N], Res[numTeams*NN];
  int i;
  for (i=0; i <N; i++) lims[i] = threads[i] = -1;
  for (i=0; i <N*NN; i++) Res[i] = -1;
#pragma omp target teams num_teams(numTeams) thread_limit(1024) map (tofrom: lims, threads, Res)
#pragma omp distribute
  for (int j=0; j < numTeams; j++) {
    if (j<N) {
      lims[j] = omp_get_num_teams();
      threads[j] = omp_get_num_threads();
    }
#pragma omp parallel for
    for (int i=j*NN; i <(j+1)*NN; i++) {
      Res[i] = i;
	if (i ==1)    printf("i= %d\n",i);
    }
    if (j == 1)  printf("Res 1 %d\n", Res[1]);
  }
  for (i=0; i <N; i++) {
    printf("i=%d lims[%d] threads[%d]\n", i, lims[i], threads[i]);
  }
  for (i=0; i <numTeams*NN; i++) {
    if (Res[i] != i) {
      printf("Failed %d %d\n",i, Res[i]);
      printf("Failed %d %d\n",i+1, Res[i+1]);
      return 1;
    }
  }
return 0;
}


