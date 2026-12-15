!----------------------------------------------------------------------!
!  USR1_DES: rough base made of fixed particles                        !
!                                                                      !
!  Called every DEM step after the contact forces are computed and     !
!  before the positions are integrated (CFNEWVALUES). The particles of !
!  the last DEM phase (DES_MMAX) form the rough base: their force is   !
!  set to cancel gravity and their linear and angular velocities and   !
!  torque to zero, so they never move. Their contacts with the flowing !
!  particles are still computed and written to the force chain output. !
!  DES_USR_VAR(1,:) flags the base (1) and the flowing particles (0);  !
!  it is written to the particle VTK files as 'User_Defined_Var_1' and !
!  read by Pysammos as Fixed_Particle.                                 !
!----------------------------------------------------------------------!
      SUBROUTINE USR1_DES

      use discretelement, only: MAX_PIP, PIJK, DES_MMAX, PMASS, FC, TOW
      use discretelement, only: DES_VEL_NEW, OMEGA_NEW, GRAV, DES_USR_VAR
      use functions, only: IS_NONEXISTENT

      IMPLICIT NONE
      INTEGER :: L

      DO L = 1, MAX_PIP
         IF(IS_NONEXISTENT(L)) CYCLE
         DES_USR_VAR(1,L) = 0.0d0
         IF(PIJK(L,5) /= DES_MMAX) CYCLE
         DES_USR_VAR(1,L) = 1.0d0
         FC(L,:) = -PMASS(L)*GRAV(:)
         TOW(L,:) = 0.0d0
         DES_VEL_NEW(L,:) = 0.0d0
         OMEGA_NEW(L,:) = 0.0d0
      ENDDO

      RETURN
      END SUBROUTINE USR1_DES
