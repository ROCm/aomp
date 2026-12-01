#include <stdio.h>
#include <omp.h>
#include <string.h>

//Shared Variables
int THREAD_LIMIT = 4;
int MAX_TEAMS = 128;
int MAX_THREADS_PER_TEAM = 256;

#ifdef WAVE_SIZE
  int WARP_SIZE = WAVE_SIZE;
#else
  int WARP_SIZE = 64;
#endif

// Set to 0 if verbose output desired
int ExitEarly = 1;
/*
 * Function: recordError
 * Description: Updates error number and prints error messages
 */
void recordError(int* error , char *message, int iteration, int * array){
  (*error)++;
  fprintf(stderr,"%s IS INCORRECT! Iteration: %d Value: %d\n", message, iteration, array[iteration]);
  if (ExitEarly) {
    fprintf(stderr, "Fail Exit Early\n");
    exit(1);
  }
}

int main()
{
  printf("warpsize %d\n", WARP_SIZE);

  //Determine which GPU type (NVIDIA or AMD)
  char* nvidia= "sm";
  char* aomp_gpu= getenv("AOMP_GPU");
  int isAMDGPU = 1;
  if(aomp_gpu && strstr(aomp_gpu, nvidia) != NULL)
    isAMDGPU = 0;

  // a hacky way to know the default number of teams
  #pragma omp target teams map(tofrom:MAX_TEAMS)
  {
    if (omp_get_team_num() == 0)
      MAX_TEAMS = omp_get_num_teams();
  }
  fprintf(stderr, "MAX_TEAMS: %d\n", MAX_TEAMS);
  //Logic for correct shared variables - AMD vs NVIDIA GPU
  if(!isAMDGPU){
    printf("%s\n", getenv("AOMP_GPU"));
    MAX_THREADS_PER_TEAM = 128;
    WARP_SIZE = 32;
  }
  
  int N = 128;
  int NN = 1024;

  int thread_num[NN];
  int team_num[NN];
  int default_dev[NN];
  int num_teams[NN];
  int num_threads[NN];
  int i;
  int correctTeamNum = -1;
  int correctNumTeams = -1;
  int errors = 0;
  int actual_num_threads_in_parallel = -1;

  //Initialize arrays
  for (i=0; i<NN; i++)
    thread_num[i]=team_num[i]=default_dev[i]=num_threads[i]=num_teams[i] = -1;
#if 1
  fprintf(stderr,"#pragma omp target teams distribute parallel for thread_limit(4)\n");
#pragma omp target teams distribute parallel for thread_limit(4) map(from:actual_num_threads_in_parallel)
  {
    for (int j = 0; j< N; j++) {
       thread_num[j] = omp_get_thread_num();
       num_threads[j] = omp_get_num_threads();
       team_num[j] = omp_get_team_num();
       num_teams[j] = omp_get_num_teams();
       default_dev[j] = omp_get_default_device();
       if (j == 0) actual_num_threads_in_parallel = omp_get_num_threads();
    }
  }
  fprintf(stderr,"    i thrd# team#  dev# num_threads num_teams\n");
  for (i=0; i<N; i++)
    fprintf(stderr," %4d  %4d  %4d  %4d %10d %10d\n",
    i,thread_num[i],team_num[i],default_dev[i],num_threads[i], num_teams[i]);
  
  //Verify Results - #pragma omp target teams distribute parallel for thread_limit(4)
  for (i = 0; i < N; i++){

    //check thread #
    if (thread_num[i] != i % actual_num_threads_in_parallel)
      recordError(&errors, "THREAD NUMBER", i, thread_num);

    //check team #
    if (i % THREAD_LIMIT == 0){
      correctTeamNum++;
      if(isAMDGPU)
        correctTeamNum = correctTeamNum % MAX_TEAMS;
    }
    if (team_num[i] != correctTeamNum)
      recordError(&errors, "TEAM NUMBER", i, team_num);

    //check device #, We use default device (0) for testing
    if (default_dev[i] != -1)
      recordError(&errors, "DEVICE NUMBER", i, default_dev);

    //check num threads
    if (num_threads[i] > actual_num_threads_in_parallel )
      recordError(&errors, "NUM THREADS", i, num_threads);

    //check num teams
    //If number of iterations is not divisible by actual_num_threads_in_parallel get the ceiling
    if(N % THREAD_LIMIT != 0)
      correctNumTeams = ((N + num_threads[i]) / num_threads[i]);
    else
      correctNumTeams = N / THREAD_LIMIT;
    if (correctNumTeams > MAX_TEAMS && isAMDGPU)
      correctNumTeams = MAX_TEAMS;

    if (num_teams[i] != correctNumTeams)
      recordError(&errors, "NUM TEAMS", i, num_teams);
  }

  //Reset Arrays
  for (i=0; i<NN; i++)
    thread_num[i]=team_num[i]=default_dev[i]=num_threads[i]=num_teams[i] = -1;

  fprintf(stderr,"#pragma omp target teams distribute parallel for\n");
#pragma omp target teams distribute parallel for
  {
    for (int j = 0; j< N; j++) {
       thread_num[j] = omp_get_thread_num();
       num_threads[j] = omp_get_num_threads();
       team_num[j] = omp_get_team_num();
       num_teams[j] = omp_get_num_teams();
       default_dev[j] = omp_get_default_device();
    }
  }
  fprintf(stderr,"    i thrd# team#  dev# num_threads num_teams\n");
  for (i=0; i<N; i++)
    fprintf(stderr," %4d  %4d  %4d  %4d %10d %10d\n",
    i,thread_num[i],team_num[i],default_dev[i],num_threads[i], num_teams[i]);

  //Verify Results - #pragma omp target teams distribute parallel for
  correctTeamNum = -1;
  correctNumTeams = -1;

  //Verify Results
  for (i = 0; i < N; i++){

    //check thread #
    if (thread_num[i] != i % num_threads[i])
      recordError(&errors, "THREAD NUMBER", i, thread_num);

    //check team #
    if (i % num_threads[i] == 0){
      correctTeamNum++;
      correctTeamNum = correctTeamNum % MAX_TEAMS;
    }

    if (team_num[i] != correctTeamNum)
      recordError(&errors, "TEAM NUMBER", i, team_num);

    //check device #, We use default device (-1) for testing
    if (default_dev[i] != -1)
      recordError(&errors, "DEVICE NUMBER", i, default_dev);

    //check num threads
    if (num_threads[i] > MAX_THREADS_PER_TEAM )
      recordError(&errors, "NUM THREADS", i, num_threads);

    //check num teams
    //If number of iterations is not divisible by MAX_THREADS_PER_TEAM get the ceiling
    if(N % MAX_THREADS_PER_TEAM != 0)
      correctNumTeams = ((N + num_threads[i] - 1) / num_threads[i]);
    else
      correctNumTeams = N / MAX_THREADS_PER_TEAM;
    if (num_teams[i] != correctNumTeams)
      recordError(&errors, "NUM TEAMS", i, num_teams);
  }
#endif
  //Reset Arrays
  for (i=0; i<NN; i++)
    thread_num[i]=team_num[i]=default_dev[i]=num_threads[i]=num_teams[i] = -1;

  fprintf(stderr,"#pragma omp target teams \n");
#pragma omp target teams
  {
       int j = omp_get_team_num();
       // Number of teams on a GPU might exceed array size, e.g., gfx942.
       if (j < N) {
         thread_num[j] = omp_get_thread_num();
         num_threads[j] = omp_get_num_threads();
         team_num[j] = omp_get_team_num();
         num_teams[j] = omp_get_num_teams();
         default_dev[j] = omp_get_default_device();
       }
  }


//Verify Results - #pragma omp target teams
  correctTeamNum = -1;
  correctNumTeams = -1;

  //Verify Results
  for (i = 0; i < N; i++){
    //Only check iterations up to MAX_TEAMS
    if(i < MAX_TEAMS){
      //check thread #
      if (thread_num[i] != 0)
        recordError(&errors, "THREAD NUMBER", i, thread_num);

      //check team #
      if (team_num[i] != i)
        recordError(&errors, "TEAM NUMBER", i, team_num);

      //check device #, We use default device (-1) for testing
      if (default_dev[i] != -1)
        recordError(&errors, "DEVICE NUMBER", i, default_dev);

      //check num threads
      if (num_threads[i] != 1 )
        recordError(&errors, "NUM THREADS", i, num_threads);

      //check num teams
      //If number of iterations is not divisible by MAX_THREADS_PER_TEAM get the ceiling

      if (num_teams[i] != MAX_TEAMS )
        recordError(&errors, "NUM TEAMS", i, num_teams);
    }
    else{
      if(thread_num[i] != -1 || team_num[i] != -1 || default_dev[i] != -1 || num_threads[i] != -1 || num_teams[i] != -1){
        fprintf(stderr, "Data after iteration %d is changed and should be untouched!!\n", MAX_TEAMS - 1);
	errors++;
      }
    }
  }
  fprintf(stderr,"    i thrd# team#  dev# num_threads num_teams\n");
  for (i=0; i<N; i++)
    fprintf(stderr," %4d  %4d  %4d  %4d %10d %10d\n",
    i,thread_num[i],team_num[i],default_dev[i],num_threads[i],num_teams[i]);

 //Print results and return total errors
  if(!errors){
    fprintf(stderr, "Success\n");
    return 0;
  }
  else {
    fprintf(stderr, "Fail\n");
    fprintf(stderr, "Errors: %d\n", errors);
    return 1;
  }
}
