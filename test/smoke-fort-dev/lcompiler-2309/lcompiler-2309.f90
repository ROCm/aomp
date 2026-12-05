! Check whether parallel clauses nested inside distribute clauses
! are handled correctly. This test checks only if the output is correct.
! The MLIR unit test that checks if __kmpc_alloc/free_shared are called:
! mlir/test/Target/LLVMIR/omptarget-distribute-alloc-share.mlir

program empty
  implicit none
  integer :: i,j
  integer :: a(100,100) 
  !$omp target teams
  !$omp distribute
  do i=1,100
  !$omp parallel do
     do j = 1,100
        a(j,i) = j
     end do
  end do
  !$omp distribute
  do i=1,100
  !$omp parallel do
     do j = 1,100
        a(j,i) = a(j,i) + j
     end do
  end do
  !$omp end target teams

  do i=1,100
     do j = 1,100
        if (a(j,i) .ne. (2 * j) ) then
           stop 1
        end if
     end do
  end do
  print *, "ok"
end program empty

