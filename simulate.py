# STOL Aircraft
# Jet Vortex Lattice Simulation
# 
# This code is in the public domain.

from matplotlib import pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "Poppins"
plt.rcParams["font.size"]   = 12

G = 9.81
RHO = 1.225

def aero_coeff(delta, i, j):
    """
    Determine the aerodynamic influence coefficient from vortex `j`
        to collocation point `i`.
    """
    xi = delta * (i + 0.75)
    xj = delta * (j + 0.25)
    return 1/2/np.pi/(xi - xj)

class VortexSheetModel(object):
    """
    Vortex sheet model of an XZ plane cross-section.
    
    The wing and jet are both represented using a vortex sheet.
    """
    def __init__(self, N_wing, N_jet=0):
        """
        Initialize this model.
        """
        self._N_wing  = N_wing
        self._N_jet   = N_jet
        self._aoa     = 0
        self._deltaCJ = 0
        self._flap    = 0

        # Have we solved since the last change?
        self.clean    = False

        # Most recent solution
        self.wing_circulation = np.zeros(N_wing)
        self.jet_circulation  = np.zeros(N_jet)

    @property
    def aoa(self):
        return self._aoa

    @property
    def deltaCJ(self):
        return self._deltaCJ

    @property
    def flap(self):
        return self._flap

    @aoa.setter
    def aoa(self, value):
        self._aoa = value
        self.clean = False

    @deltaCJ.setter
    def deltaCJ(self, value):
        self._deltaCJ = value
        self.clean = False

    @flap.setter
    def flap(self, value):
        self._flap = value
        self.clean = False
    
    def solve(self):
        """
        Solve this model and store the circulation results.
        """
        # Initialize
        N = self._N_wing + self._N_jet
        A = np.zeros((N, N))
        delta = 1/self._N_wing
        
        # Convert angles to degrees
        aoa = np.pi / 180 * self._aoa
        flap = np.pi / 180 * self._flap

        # Jet coupling strength
        beta = 0.5*self._deltaCJ
        
        # Wing collocation constraints
        for i in range(N):
            for j in range(N):
                A[i, j] = aero_coeff(delta, i, j)

        # Jet collocation constraints
        if self._N_jet > 0:
            B = np.zeros((self._N_jet, N))
            kd = lambda i, j: 1 if i == j else 0
            for i in range(self._N_wing, N):
                for j in range(N):
                    B[i-self._N_wing, j] = kd(i, j) + beta*(A[i,j] - A[i-1,j])
            A[self._N_wing:, :] = B

        # Compute RHS
        b = np.zeros(N)
        b[:self._N_wing] = -aoa
        if self._N_jet > 0: b[self._N_wing] -= beta*flap

        # Solve
        gamma = -np.linalg.inv(A) @ b

        # Save and mark clean
        self.wing_circulation = gamma[:self._N_wing]
        self.jet_circulation  = gamma[self._N_wing:]
        self.clean = True

    @property
    def cl(self):
        """
        Determine the *sectional* coefficient of lift.
        """
        if not self.clean: self.solve()
        return 2 * ( np.sum(self.wing_circulation) + np.sum(self.jet_circulation) )
