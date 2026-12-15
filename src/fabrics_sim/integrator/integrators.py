# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.                          
                                                                                                     
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

import os
import yaml

import torch
import time

class DisplacementIntegrator():
    """
    Creates the displacement integrator for the fabric
    to produce new positions and velocities.
    """
    def __init__(self, fabric):
        """
        Constructor. Saves off the fabric object.
        """
        self._fabric = fabric
    
    def step(self, joint_position, joint_velocity, joint_accel, timestep):
        """
        Evolves the states of the fabric (position and velocity)
        by following the displacement integration equations.
        -----------------------------
        @param joint_position: batched current position, bxn
        @param joint_velocity: batched current velocity, bxn
        @param timestep: float, amount of time per step
        @return joint_position: batched new position, bxn
        @return joint_velocity: batched new velocity, bxn
        @return joint_accel: batched new acceleration, bxn
        """
        
        self._masses, self._forces, self._masses_inv = self._fabric(joint_position, joint_velocity, timestep)
        joint_accel = -torch.bmm(self._masses_inv, self._forces.unsqueeze(2)).squeeze(2)
        joint_position = joint_position + timestep * joint_velocity + .5 * timestep ** 2 * joint_accel
        joint_velocity = joint_velocity + timestep * joint_accel

        return joint_position, joint_velocity, joint_accel

class ExplicitEulerIntegrator():
    """
    Creates the explicit Euler integrator for the fabric
    to produce new positions and velocities.
    """
    def __init__(self, fabric):
        """
        Constructor. Saves off the fabric object.
        """
        self._fabric = fabric
    
    def step(self, joint_position, joint_velocity, timestep):
        """
        Evolves the states of the fabric (position and velocity)
        by following the displacement integration equations.
        -----------------------------
        @param joint_position: batched current position, bxn
        @param joint_velocity: batched current velocity, bxn
        @param timestep: float, amount of time per step
        @return joint_position: batched new position, bxn
        @return joint_velocity: batched new velocity, bxn
        @return joint_accel: batched new acceleration, bxn
        """
        
        self._masses, self._forces, self._masses_inv = self._fabric(joint_position, joint_velocity, timestep)
        joint_accel = -torch.bmm(self._masses_inv, self._forces.unsqueeze(2)).squeeze(2)
        joint_position = joint_position + timestep * joint_velocity
        joint_velocity = joint_velocity + timestep * joint_accel

        return joint_position, joint_velocity, joint_accel

class SymplecticEulerIntegrator():
    """
    Creates the symplectic Euler integrator for the fabric
    to produce new positions and velocities.
    """
    def __init__(self, fabric):
        """
        Constructor. Saves off the fabric object.
        """
        self._fabric = fabric
    
    def step(self, joint_position, joint_velocity, timestep):
        """
        Evolves the states of the fabric (position and velocity)
        by following the displacement integration equations.
        -----------------------------
        @param joint_position: batched current position, bxn
        @param joint_velocity: batched current velocity, bxn
        @param timestep: float, amount of time per step
        @return joint_position: batched new position, bxn
        @return joint_velocity: batched new velocity, bxn
        @return joint_accel: batched new acceleration, bxn
        """
        
        self._masses, self._forces, self._masses_inv = self._fabric(joint_position, joint_velocity, timestep)
        joint_accel = -torch.bmm(self._masses_inv, self._forces.unsqueeze(2)).squeeze(2)
        joint_velocity = joint_velocity + timestep * joint_accel
        joint_position = joint_position + timestep * joint_velocity

        return joint_position, joint_velocity, joint_accel
