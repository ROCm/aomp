#include <stdio.h>
#include <omp.h>

int main()
{
  int N = 131072;

  int a[N]; int b[N]; int t[N];
  for (int i=0; i<N; i++) {
    a[i]=0;
    b[i]=i;
  }

#pragma omp target teams distribute parallel for num_teams(N/256) 
    for (int j = 0; j< N; j++) {
      a[j]=b[j];
#ifdef GPUINFO
      t[j] = omp_get_team_num();
#endif
  }
  int rc = 0;
  int lastW = -1;
  printf("X  thread team\n");
  for (int i=0; i<N; i++) {
    if (a[i] != b[i] ) {
      rc++;
      printf ("Wrong varlue: a[%d]=%d\n", i, a[i]);
    }
#ifdef GPUINFO
    if (t[i] != lastW) {
      printf("X %6d %4d\n", i, t[i]);
      lastW = t[i];
    }
#endif
  }
  if (!rc)
    printf("Success\n");

  return rc;
}
