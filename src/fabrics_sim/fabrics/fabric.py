# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.                          
                                                                                                     
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

import os
import time

import numpy as np
import torch
import warp as wp
import yaml

from fabrics_sim.fabrics.taskmap_container import TaskmapContainer
from fabrics_sim.integrator.discrete_energization import discrete_geometric_acceleration
from fabrics_sim.taskmaps.robot_frame_origins_taskmap import (
    RobotFrameOriginsTaskMap,
    begin_fk_pool_step,
    end_fk_pool_step,
)
from fabrics_sim.utils.math_utils import inverse_metric
from fabrics_sim.utils.path_utils import (
    get_params_path,
    get_robot_urdf_path,
    get_robot_usd_path,
)
from fabrics_sim.utils.utils import jacobian, jvp
from fabrics_sim.utils.warp_compat import HAS_NEWTON, ModelBuilder, parse_urdf


# NOTE: Got this from Nathan.
@wp.kernel
def accel_constraint_proj_kernel(
        # inputs
        batch_qdd: wp.array(dtype=float, ndim=2),
        cspace_dim: int,
        accel_limits: wp.array(dtype=float, ndim=1),
        # output (can be the same as the corresponding batch_qdd input)
        batch_qdd_scaled: wp.array(dtype=float, ndim=2)):
    batch_index = wp.tid()
    min_scalar = float(1.)

    for i in range(cspace_dim):
        qdd_abs = abs(batch_qdd[batch_index, i])
        accel_limit = accel_limits[i]

        if qdd_abs > accel_limit:
            scalar = accel_limit / qdd_abs
            if scalar < min_scalar:
                min_scalar = scalar

    for i in range(cspace_dim):
        batch_qdd_scaled[batch_index, i] = min_scalar * batch_qdd[batch_index, i]

class AccelConstraint(torch.autograd.Function):
    
    @staticmethod
    def forward(ctx, qdd, allocated_data):

        # Hold onto recording of kernel launches.
        ctx.tape = wp.Tape()

        # Hold onto inputs and ouputs
        ctx.qdd = wp.torch.from_torch(qdd)
        ctx.allocated_data = allocated_data

        with ctx.tape:
            batch_size = qdd.shape[0]
            wp.launch(kernel=accel_constraint_proj_kernel,
                      dim=batch_size,
                      inputs=[
                          ctx.qdd,
                          ctx.allocated_data['cspace_dim'],
                          ctx.allocated_data['accel_limits']],
                      outputs=[
                          ctx.allocated_data['qdd_scaled']],
                      device=ctx.allocated_data['device'])

        return wp.torch.to_torch(ctx.allocated_data['qdd_scaled'])

    @staticmethod
    def backward(ctx, adj_qdd_scaled):
        #grads = { ctx.allocated_data['qdd_scaled']:
        #            wp.torch.from_torch(adj_qdd_scaled) }

        ctx.allocated_data['qdd_scaled'].grad = wp.torch.from_torch(adj_qdd_scaled)
    
        # Calculate gradients
        #ctx.tape.backward(grads=grads)
        ctx.tape.backward()

        # Return adjoint w.r.t. inputs
        #return (wp.torch.to_torch(ctx.tape.gradients[ctx.qdd]), None)
        return (wp.torch.to_torch(ctx.tape.gradients[ctx.qdd]), None)

class BaseFabric(torch.nn.Module):
    """
    Implements base graph for combining fabric components together.
    Handles the creation of task map containers which hold task maps,
    fabric terms, and energies. Performs pullback and combine operations.
    """
    def __init__(self, device, batch_size, timestep, fabric_params_filename, fabric_params=None,
                 graph_capturable=True, inverse_impl="ldu"):
        # TODO: need to place comments on inputs here
        """
        Constructor.
        -----------------------------------------
        @param device: type str that sets the cuda device for the fabric
        @param fabric_params_filename: str, filename for the fabric parameters
        @param fabric_params: dict, of fabric parameters
        @param inverse_impl: str, mass-matrix inverse method for the captured
            path ('ldu' (default; PD, non-symmetric ok) | 'cholesky' |
            'gauss_jordan' | 'diagonal' for explicitly diagonal metrics).
            See math_utils.inverse_metric.
        """
        self.batch_size = batch_size
        self.graph_capturable = graph_capturable
        # Inverse method for the graph-capturable path. Eager always uses
        # torch.inverse as the reference (graph-safety irrelevant there).
        self.inverse_impl = inverse_impl
        super(BaseFabric, self).__init__()

        # Preload all kernels to get around issues where at times a kernel can't be found. Happens
        # With multi-gpu training for some reason.
        #wp.force_load(device)

        # This is a list of containers that hold task maps with associated fabric and energy terms.
        # One container holds one task map, but potentially many fabric and energy terms.
        self.taskmap_containers = dict()
        # Dictionary of features that are passed to fabric terms.
        self.fabrics_features = dict()
        # Dictionary of external perturbation force associated with a taskmap.
        self.external_forces = dict()
        # Robot model
        self.model = None
        self.robot_name = None
        self.urdfpy_robot = None
        self.joints_meta = []
        # Mimic-joint bookkeeping, populated by _partition_mimic_joints. For
        # URDFs without <mimic> tags this stays as a "no-mimic" sentinel:
        # has_mimics=False and identity maps.
        self._mimic_info = {"has_mimics": False}
        self._fd_q_eps = None
        self.batch_size = batch_size
        # List of NN modules
        self.module_list = torch.nn.ModuleList()

        # Save which device the fabric will live on
        self.device = device

        # Fabric parameters
        self.fabric_params = None
        if fabric_params is not None:
            self.fabric_params = fabric_params
        else:
            self.load_params(fabric_params_filename)

        # Extra data for acceleration and jerk limiting.
        # TODO: use jerk limits, accel limits, and jerk model to back out new acceleration limits
        # that also respect jerk limits.
        # TODO: need to make this update if there is a shift in timestep
        self.accel_limits = torch.tensor(self.fabric_params['joint_limits']['acceleration'], device=self.device)
        self.jerk_limits = torch.tensor(self.fabric_params['joint_limits']['jerk'], device=self.device)

        # Check to make sure number of values specific for jerk and accel constraints are the same
        assert self.accel_limits.shape[0] == self.jerk_limits.shape[0],\
            "Number of values for accel limits must match that of jerk limits in yaml."

        # Allocate data needed for acceleration and jerk limiting.
        self.allocated_data = { 'cspace_dim': self.accel_limits.shape[0],
                                'accel_limits': None,
                                'qdd_scaled': None,
                                'timestep': None,
                                'device': self.device }

        self.update_accel_limits(timestep)

        # Handed to every fabric term as it is added; the velocity-limit damper
        # needs it to integrate itself analytically.
        self._timestep = timestep

        self.joint_names = []

    def update_accel_limits(self, timestep):
        """
        Calculate new acceleration limits that respect both the original acceleration limits
        and jerk limits.
        -----------------------------------------
        @param timestep: timestep for fabric
        """
        # If there is a change in timestep, we need to update the acceleration limit.
        if self.allocated_data['timestep'] is None or\
                abs(self.allocated_data['timestep'] - timestep) > 1e-6:
            # Set new acceleration limits to original acceleration limits.
            new_accel_limits = torch.clone(self.accel_limits).detach()
            for i in range(new_accel_limits.shape[0]):
                # If acceleration limit is too aggressive for jerk limit, then
                # update acceleration limit.
                if (2. * self.accel_limits[i]) / timestep > self.jerk_limits[i]:
                    new_accel_limits[i] = (self.jerk_limits[i] * timestep) / 2.

            # Save updated accel limits
            self.allocated_data['accel_limits'] =\
                    wp.torch.from_torch(new_accel_limits)
            
            # Save updated timestep
            self.allocated_data['timestep'] = timestep

    def load_params(self, fabric_params_filename):
        path = get_params_path()
        config_path = os.path.join(path, fabric_params_filename)
        with open(config_path, 'r', encoding='utf-8') as file:
            self.fabric_params = yaml.safe_load(file)

        self.fabric_params = self.fabric_params['fabric_params']

    def add_taskmap(self, taskmap_name, taskmap, graph_capturable):
        """
        Creates a taskmap container by passing the name of and task map itself.
        -----------------------------
        @param taskmap_name: name for the task map
        @param taskmap: taskmap itself
        """
        # Create new taskmap container with taskmap name if it doesn't already exist and
        # add to containers.
        if taskmap_name not in self.taskmap_containers:
            if isinstance(taskmap, RobotFrameOriginsTaskMap):
                for container in self.taskmap_containers.values():
                    other = container.taskmap
                    if isinstance(other, RobotFrameOriginsTaskMap):
                        if taskmap.share_kinematics_with(other):
                            break
            self.taskmap_containers[taskmap_name] =\
                TaskmapContainer(taskmap_name, taskmap, graph_capturable=graph_capturable)

        # Set fabric features associated with this task map to None if features do not yet
        # exist.
        # Set external forces assicated with this task map to None to initialize.
        if taskmap_name not in self.fabrics_features:
            self.fabrics_features[taskmap_name] = None
            self.external_forces[taskmap_name] = None
    
    def add_fabric(self, taskmap_name, fabric_name, fabric):
        """
        Adds a fabric term to an existing taskmap container.
        -----------------------------
        @param taskmap_name: name for the task map
        @param fabric_name: name for the fabric term
        @param fabric: fabric term itself
        """
        # Find target taskmap container and add fabric to this container.
        fabric.set_timestep(self._timestep)
        self.taskmap_containers[taskmap_name].add_fabric(fabric_name, fabric)

        # Allocate features and associate with both taskmap and fabric.
        try:
            self.fabrics_features[taskmap_name][fabric_name] = None
        except:
            if self.fabrics_features[taskmap_name] is None:
                self.fabrics_features[taskmap_name] = { fabric_name: None }
            else:
                self.fabrics_features[taskmap_name][fabric_name] = None

    def add_energy(self, taskmap_name, energy_name, energy):
        """
        Adds an energy term to an existing taskmap container.
        -----------------------------
        @param taskmap_name: name for the task map
        @param energy_name: name for the energy term
        @param energy: energy term itself
        """
        # Find target taskmap container and add energy to this container.
        self.taskmap_containers[taskmap_name].add_energy(energy_name, energy)

    def eval_container(self, container, q, qd, fabric_features, external_force,
                       accum=None, q_eps=None):
        """
        Evaluates a taskmap container by evaluating the task map states,
        evaluating the fabric and energy terms in this task map, and pulling
        back and combining all components from the task map.
        -----------------------------
        @param container: taskmap container itself
        @param q: root position
        @param qd: root velocity
        @param fabric_features: dictionary of features associated with components
        living in this task map
        @return root_metric: metric(mass) of the combined system in the root
        @return root_geometric_force: force produced by geometries combined in the root
        @return root_potential_force: force produced by potentials combined in the root
        @return root_energy_metric: metric(mass) of the energy in the root
        @return root_energy_force: force produced by energy combined in the root
        @return energy: energy from this task map
        """
        
        x, jac, curvature_force = container.eval_kinematics(q, qd, q_eps)
        xd = container.taskmap.map_velocity(qd, jac)
        
        # TODO: not sure if we still need these.
        q.grad = None
        qd.grad = None

        # Calculate leaf metrics and accelerations.
        M_leaf, potential_force, geometric_force = \
                container.eval_fabrics(x, xd, fabric_features, external_force)

        # Calculate root metric in batch.
        # NOTE: the root_metric is not differentiable because it leverages the jacobian
        # which based on it being constructed via derivates, loses it's differentiability.
        # This is only the case where the forward maps come from Warp because Warp
        # does not yet currently support double derivatives.
        # Pull leaf quantities to root space via the taskmap's own pullback
        # (identity etc. skip the matmuls). curvature_force is folded in first.
        tm = container.taskmap

        # In-place path: pull each component straight into the shared root
        # accumulators (graph-capture path), skipping the per-term buffers.
        if accum is not None:
            if M_leaf is not None:
                tm.pullback_metric_into(accum["metric"], M_leaf, jac)
            if potential_force is not None:
                tm.pullback_force_into(accum["potential_force"], potential_force, jac)
                # Curvature force from potential space lands in the geometric force.
                if curvature_force is not None:
                    leaf_curv_force = torch.bmm(M_leaf, curvature_force.unsqueeze(2)).squeeze(2)
                    tm.pullback_force_into(accum["geometric_force"], leaf_curv_force, jac)
            if geometric_force is not None:
                leaf_geometric_force = geometric_force
                if curvature_force is not None:
                    leaf_geometric_force = leaf_geometric_force + torch.bmm(M_leaf, curvature_force.unsqueeze(2)).squeeze(2)
                tm.pullback_force_into(accum["geometric_force"], leaf_geometric_force, jac)

            M_energy, energy_force, energy = container.eval_energies(x, xd)
            if M_energy is not None:
                tm.pullback_metric_into(accum["energy_metric"], M_energy, jac)
                leaf_energy_force = energy_force
                if curvature_force is not None:
                    leaf_energy_force = leaf_energy_force + torch.bmm(M_energy, curvature_force.unsqueeze(2)).squeeze(2)
                tm.pullback_force_into(accum["energy_force"], leaf_energy_force, jac)
            if energy is not None:
                accum["energy"].add_(energy)
            return None

        root_metric = None
        if M_leaf is not None:
            root_metric = tm.pullback_metric(M_leaf, jac)

        root_potential_force = None
        root_geometric_force = None
        root_curv_force_from_potential = None
        if potential_force is not None:
            root_potential_force = tm.pullback_force(potential_force, jac)
            # Curvature force from potential space, added into the geometric force.
            if curvature_force is not None:
                leaf_curv_force = torch.bmm(M_leaf, curvature_force.unsqueeze(2)).squeeze(2)
                root_curv_force_from_potential = tm.pullback_force(leaf_curv_force, jac)
        if geometric_force is not None:
            leaf_geometric_force = geometric_force
            if curvature_force is not None:
                leaf_geometric_force = leaf_geometric_force + torch.bmm(M_leaf, curvature_force.unsqueeze(2)).squeeze(2)
            root_geometric_force = tm.pullback_force(leaf_geometric_force, jac)
        # Need to add the curvature force from the potential force space to the geometric force
        if root_curv_force_from_potential is not None:
            if root_geometric_force is None:
                root_geometric_force = root_curv_force_from_potential
            else:
                root_geometric_force = root_geometric_force + root_curv_force_from_potential

        # Pullback energy mass and force--------------------------------------------------------
        M_energy, energy_force, energy = \
                container.eval_energies(x, xd)

        root_energy_metric = None
        root_energy_force = None
        if M_energy is not None:
            root_energy_metric = tm.pullback_metric(M_energy, jac)

            leaf_energy_force = energy_force
            if curvature_force is not None:
                leaf_energy_force = leaf_energy_force + torch.bmm(M_energy, curvature_force.unsqueeze(2)).squeeze(2)
            root_energy_force = tm.pullback_force(leaf_energy_force, jac)

        return (root_metric, root_geometric_force, root_potential_force,
                root_energy_metric, root_energy_force, energy)

    def eval_natural(self, q, qd, timestep): #, metric_out, force_out, metric_inv_out):
        """
        Calculates the total system metric (mass), M, and force, f, for this equation:
        M qdd + f = 0
        Calculations include system mass, geometric force, potential force, energy mass and force,
        energization, and additional damping.
        -----------------------------
        @param q: batched root position, bxn
        @param qd: batched root velocity, bxn
        @return metric: batched metric (mass) of the resulting fabric, bxnxn
        @return force: batched force of teh resulting fabric, bxn
        @return metric_inv: inverse of batched metric (mass), bxnxn
        """

#        # Check to see if batch size has changed and this fabric is using a robot model
#        if q.shape[0] != self.batch_size and self.model is not None:
#            self.batch_size = q.shape[0]
#            self.load_robot(self.robot_name, self.batch_size)

        # FK cache hits are only served inside this step window (closed at
        # the end of this method); external taskspace queries compute fresh.
        begin_fk_pool_step()
        try:
            # Zero out tensors
            if self.graph_capturable:
                self.root_metrics.zero_().detach_()
                self.root_geometric_forces.zero_().detach_()
                self.root_potential_forces.zero_().detach_()
                self.root_energy_metrics.zero_().detach_()
                self.root_energy_forces.zero_().detach_()
                self.energies.zero_().detach_()
            else:
                self.root_metrics = torch.zeros_like(self.root_metrics)
                self.root_geometric_forces = torch.zeros_like(self.root_geometric_forces)
                self.root_potential_forces = torch.zeros_like(self.root_potential_forces)
                self.root_energy_metrics = torch.zeros_like(self.root_energy_metrics)
                self.root_energy_forces = torch.zeros_like(self.root_energy_forces)
                self.energies = torch.zeros_like(self.energies)

            # A trainable term can save q_eps even when observations do not
            # require gradients. Retained forwards must own their input storage.
            if torch.is_grad_enabled():
                q_eps = q + 1e-5 * qd
            else:
                q_eps = self._fd_q_eps
                if q_eps is None or q_eps.shape != q.shape:
                    # The buffer must remain writable after leaving inference mode.
                    with torch.inference_mode(False):
                        self._fd_q_eps = q_eps = torch.empty_like(q)
                torch.add(q, qd, alpha=1e-5, out=q_eps)

            # Graph-capture path: pull every container's components straight into
            # the root accumulators (no per-term intermediates, no separate adds).
            accum = None
            if self.graph_capturable:
                accum = {"metric": self.root_metrics,
                         "geometric_force": self.root_geometric_forces,
                         "potential_force": self.root_potential_forces,
                         "energy_metric": self.root_energy_metrics,
                         "energy_force": self.root_energy_forces,
                         "energy": self.energies}

            # Cycle through each taskmap container, evaluating all components in that container, pulling
            # them to the root, and adding the results to the respective lists above.
            for container in self.taskmap_containers.values():
                # Skip containers with no fabric terms or energies: they contribute
                # nothing to the metric/force/energy, and evaluating them wastes a
                # full taskmap forward (twice, for the curvature finite-difference).
                # e.g. ``body_points`` exists only so set_features can read sphere
                # positions for the collision kernel — its FK is already done there.
                if not container._fabrics and not container._energies:
                    continue
                if accum is not None:
                    self.eval_container(container, q, qd,
                                        self.fabrics_features[container.name],
                                        self.external_forces[container.name],
                                        accum, q_eps)
                    continue
                # Evaluate the taskmap container with results already pulled to the root.
                (root_metric, root_geometric_force, root_potential_force,
                        root_energy_metric, root_energy_force, energy) =\
                                self.eval_container(container, q, qd,
                                                    self.fabrics_features[container.name],
                                                    self.external_forces[container.name],
                                                    q_eps=q_eps)

                # The captured path accumulated directly and continued above.
                if root_metric is not None:
                    self.root_metrics = self.root_metrics + root_metric
                if root_geometric_force is not None:
                    self.root_geometric_forces = self.root_geometric_forces + root_geometric_force
                if root_potential_force is not None:
                    self.root_potential_forces = self.root_potential_forces + root_potential_force
                if root_energy_metric is not None:
                    self.root_energy_metrics = self.root_energy_metrics + root_energy_metric
                if root_energy_force is not None:
                    self.root_energy_forces = self.root_energy_forces + root_energy_force
                if energy is not None:
                    self.energies = self.energies + energy


            metric = self.root_metrics
            geometric_force = self.root_geometric_forces
            potential_force = self.root_potential_forces
            energy_metric = self.root_energy_metrics
            energy_force = self.root_energy_forces
            energy = self.energies.squeeze(1)

            # Calculate resultant geometric acceleration, its energization, and
            # add potential force, and damping.

            # Calculate inverse of mass once and use in several places. The captured
            # path uses a selectable graph-safe inverse (self.inverse_impl); eager
            # uses torch.inverse as the reference.
            if self.graph_capturable:
                inverse_metric(self.inverse_impl, metric, self.metric_inv,
                               self._inverse_bufs, self.device)
            else:
                self.metric_inv = torch.inverse(metric)

            # Calculate geometry acceleration.
            joint_accel = -self._root_metric_vector_product(self.metric_inv, geometric_force)

            # Calculate energization cofficient.
            scaling = (1./ (torch.bmm(torch.bmm(qd.unsqueeze(2).transpose(1,2), energy_metric),
                                 qd.unsqueeze(2)) + 1e-6)).squeeze(2)
            alpha = -scaling * (torch.bmm(qd.unsqueeze(2).transpose(1,2),
                                          torch.bmm(energy_metric, joint_accel.unsqueeze(2)) +\
                                          energy_force.unsqueeze(2))).squeeze(2)

            # Writing everything directly in natural form.
            # Calculate mass times velocity once and it will be used in two places:
            #   1) energization
            #   2) additional cspace damping
            mass_velocity = self._root_metric_vector_product(metric, qd)
            # Energized geometric force
            joint_force_energized =\
                    geometric_force - alpha * mass_velocity
            if self.fabric_params.get('discrete_energization', False):
                geometric_accel = joint_accel + alpha * qd
                geometric_accel = discrete_geometric_acceleration(
                    qd, geometric_accel, energy_metric, timestep)
                joint_force_energized = -self._root_metric_vector_product(metric, geometric_accel)
            force = joint_force_energized # set force to energized geometries

            # Add potential force if exists
            if potential_force is not None:
                force = force + potential_force

            # Add damping - this gain should always be specified in YAML file.
            damping_gain = self.fabric_params['cspace_damping']['gain']
            force = force + damping_gain * mass_velocity
            if self.fabric_params['speed_control']['active']:
                speed_control_damping =\
                        (energy > self.fabric_params['speed_control']['energy_target']) *\
                        self.fabric_params['speed_control']['damping']
                force = force + speed_control_damping.unsqueeze(1) * mass_velocity

            # Acceleration limits.
            if self.fabric_params['joint_limits']['active'] is True:
                # Calculate acceleration
                qdd = -self._root_metric_vector_product(self.metric_inv, force)

                # Scaled acceleration that respects acceleration limits and jerk limits.
                qdd_scaled = self.limit_accel_jerk(qdd)

                # Calculate associated force.
                force = -self._root_metric_vector_product(metric, qdd_scaled)

        except BaseException:
            # A failed evaluation consumes the one-shot damping position of every attractor, including those this evaluation never
            # reached (failure upstream of the term).
            self._clear_leaf_one_shot_state()
            raise
        finally:
            # Close the FK-cache hit window and drop its entries: q may be
            # rewritten between steps by mechanisms the torch version counter
            # can't see (e.g. raw warp kernels). Within-step sharing unaffected.
            end_fk_pool_step()
        return (metric, force, self.metric_inv)

    def _clear_leaf_one_shot_state(self):
        """Drop the one-shot damping position on every fabric term (failure path of eval_natural only; a successful force_eval
        consumes it itself)."""
        for container in getattr(self, 'taskmap_containers', {}).values():
            for term in container.fabric_terms():
                if getattr(term, '_damping_position', None) is not None:
                    term._damping_position = None

    def _root_metric_vector_product(
        self, metric: torch.Tensor, vector: torch.Tensor
    ) -> torch.Tensor:
        # The diagonal solver already requires a diagonal root metric. Keep
        # the eager dense path as a reference; leaf/energy metrics may be dense.
        if self.graph_capturable and self.inverse_impl == "diagonal":
            return metric.diagonal(dim1=1, dim2=2) * vector
        return torch.bmm(metric, vector.unsqueeze(2)).squeeze(2)

    def forward(self, q, qd, timestep): #, metric_out, force_out, metric_inv_out):
        """
        Evaluates fabric's combined mass and force.
        -----------------------------
        @param q: batched root position, bxn
        @param qd: batched root velocity, bxn
        @return metric: batched metric (mass) of the resulting fabric, bxnxn
        @return force: batched force of teh resulting fabric, bxn
        @return metric_inv: inverse of batched metric (mass), bxnxn
        """

        return self.eval_natural(q, qd, timestep) #, metric_out, force_out, metric_inv_out)

    def get_fabric_term(self, taskmap_name, fabric_name):
        """
        Returns the fabric term
        -----------------------------
        @param taskmap_name: str, name of the task map where the fabric term lives
        @param fabric_name: str, name of the fabric term
        @return fabric_term: fabric object
        """

        fabric_term = self.taskmap_containers[taskmap_name].get_fabric(fabric_name)

        return fabric_term
    
    def get_taskmap(self, taskmap_name):
        """
        Returns the task map.
        -----------------------------
        @param taskmap_name: str, name of the task map
        @return taskmap: taskmap object
        """
        taskmap = self.taskmap_containers[taskmap_name].taskmap

        return taskmap

    def get_taskmap_position(self, taskmap_name):
        """
        Returns the last evaluated taskmap position.
        -----------------------------
        @param taskmap_name: str, name of the task map
        @return x: batched taskmap position, bxm
        """

        return self.taskmap_containers[taskmap_name].x
    
    def get_taskmap_jacobian(self, taskmap_name):
        """
        Returns the last evaluated taskmap jacobian.
        -----------------------------
        @param taskmap_name: str, name of the task map
        @return x: batched taskmap jacobian, bxmxn
        """

        return self.taskmap_containers[taskmap_name].jac

    def rescale_velocity_max(self, decimation):
        """Divide every speed-controlled term's velocity cap by ``decimation``.

        When the fabric is integrated with a decimation of D (D integration
        sub-steps per control period) and its velocity is transmitted as a
        feed-forward target to a downstream PD tracking controller, that velocity
        is effectively scaled by D. Dividing the in-fabric ``velocity_max`` by D
        keeps the commanded velocity within the intended cap.

        Multiplicative: repeated calls compose, so a caller tracking its own
        running factor can retarget the cap by passing the ratio. Safe before or
        after graph capture.

        Args:
            decimation: integration decimation (positive).
        """
        for container in self.taskmap_containers.values():
            for term in container.fabric_terms():
                term.rescale_velocity_max(decimation)

    def speed_controlled_taskmaps(self):
        """Names of the taskmaps whose attractor enforces a velocity cap.

        These are the names set_speed_scale() accepts. A body part can own more
        than one — an arm has both its cspace attractor and its palm attractor,
        which cap different spaces in different units — so the taskmap, not the
        body part, is the unit a speed scale applies to.

        Returns:
            Taskmap names, in the fabric's container order.
        """
        names = []
        for name, container in self.taskmap_containers.items():
            if any(term.has_speed_control for term in container.fabric_terms()):
                names.append(name)
        return names

    def set_speed_scale(self, scale, taskmap_names, validate=True):
        """Set the velocity-cap derating factor on the named taskmaps' attractors.

        Absolute, not multiplicative — this replaces whatever scale is in force,
        including the per-robot YAML value, so a caller annealing or randomizing
        speed owns the whole factor and cannot silently compound with the
        configured one. A float applies uniformly across the batch; a
        per-environment tensor randomizes the cap across it; given before the
        fabric's first step it is held and applied once the batch is built.

        A tensor's range check (every entry in (0, 1], NaN rejected) runs ONCE
        here, at the fabric, and the terms are then written with
        ``validate=False``: one fused reduction and one device-to-host sync per
        call, not one per attractor. ``validate=False`` skips that check
        entirely for a caller that already bounds the values (a per-env sampler
        drawing from a fixed interval) and keeps a per-step push sync-free. A
        NaN or out-of-range entry is then applied unchecked: the shape and
        length checks below stay unconditional, the range check does not, so a
        sync-free push trades the NaN guard for the sync. See
        Attractor.set_speed_scale.

        Naming the taskmaps is required rather than defaulting to all of them:
        caps are configured per attractor, and a fabric-wide default would let
        one call silently flatten that. Scaling everything stays a one-liner,
        but an explicit one — pass speed_controlled_taskmaps().

        Every name, and a tensor's length against the fabric's batch, is checked
        before anything is written, so a bad name or a mis-sized tensor cannot
        leave the fabric with the scale applied to only some of its attractors,
        or held as pending by the ones not yet built.

        Args:
            scale: float or per-environment tensor in (0, 1].
            taskmap_names: one taskmap name, or a sequence of them.
            validate: check every tensor entry lies in (0, 1] and is not NaN,
                once per call (default True); False = sync-free, unchecked.

        Raises:
            ValueError: if any name has no speed-controlled attractor, a
                tensor's length does not match the fabric's batch size, or
                (``validate=True``) a tensor entry is outside (0, 1] or NaN.
        """
        # Materialize before the two passes below: a caller passing a generator
        # would otherwise have it consumed by the name check, leaving nothing to
        # apply the scale to and silently capping nothing.
        if isinstance(taskmap_names, str):
            taskmap_names = [taskmap_names]
        else:
            taskmap_names = list(taskmap_names)
        speed_controlled = self.speed_controlled_taskmaps()
        unknown = [name for name in taskmap_names
                   if name not in speed_controlled]
        if unknown:
            raise ValueError(
                f"taskmaps {unknown} have no speed-controlled attractor; "
                f"expected names from {speed_controlled}")
        # The fabric knows the batch the tensor has to match (fixed at
        # construction), so a wrong-length tensor is refused here, at the push
        # the caller made, rather than one or more steps later from inside an
        # attractor's build. Without this, a not-yet-built attractor would
        # accept the tensor as pending while a built one raised, leaving some
        # terms holding a scale destined to fail at their build. Shape-only:
        # no device synchronization.
        if torch.is_tensor(scale) and scale.dim() > 0 \
                and scale.shape[0] != self.batch_size:
            raise ValueError(
                f"speed_scale has {scale.shape[0]} entries but this fabric is "
                f"batched over {self.batch_size} environments")
        if torch.is_tensor(scale) and scale.dim() > 0 and validate:
            # The fabric fans one tensor out to every targeted attractor, so
            # the fused inside-(0, 1] reduction (NaN compares False against
            # both bounds and is rejected too) runs once here, before any
            # write, and the terms are told not to repeat it: one sync per
            # call instead of one per attractor, and no term is written when
            # the tensor is bad.
            if bool(torch.any(~((scale > 0.) & (scale <= 1.)))):
                raise ValueError(
                    "speed_scale entries must be in (0, 1] (NaN is rejected)")
            validate = False
        for name in taskmap_names:
            for term in self.taskmap_containers[name].fabric_terms():
                if term.has_speed_control:
                    term.set_speed_scale(scale, validate=validate)

    def allocate_scaled_accel(self):
        # If memory has not yet been allocated for the scaled acceleration
        # or if the batch size has changed, then re-allocate.
        #if self.allocated_data['qdd_scaled'] is None or\
        #   self.allocated_data['qdd_scaled'].shape[0] != qdd.shape[0]:
        self.allocated_data['qdd_scaled'] = wp.zeros(shape=(self.batch_size, self._num_joints), device=self.device)

    def limit_accel_jerk(self, qdd):

        # First check that number of joints set by qdd matches cspace dim of projection kernel
        assert qdd.shape[1] == self.allocated_data['cspace_dim'],\
            "Number of joints does not match number of values specified in yaml for acceleration and jerk limits."

        return AccelConstraint.apply(qdd, self.allocated_data)

    def get_joint_names(self):
        return self.joint_names

    @property
    def num_joints(self):
        return self._num_joints

    @property
    def full_joint_names(self):
        """All actuated joint names INCLUDING mimics, in URDF traversal order.
        For non-mimic URDFs this equals ``joint_names``."""
        if self._mimic_info and self._mimic_info.get("has_mimics"):
            return list(self._mimic_info["full_joint_names"])
        return list(self.joint_names)

    @property
    def num_joints_full(self):
        """Total actuated DOF count INCLUDING mimics. Equals ``num_joints``
        for non-mimic URDFs."""
        if self._mimic_info and self._mimic_info.get("has_mimics"):
            return self._mimic_info["num_full"]
        return self._num_joints

    def expand_q(self, q):
        """Expand an INDEPENDENT-DOF cspace vector to the FULL-DOF vector
        used by downstream consumers that index by ``full_joint_names``
        (the kinematics, the Isaac Sim articulation, etc.).

        :param q: ``(B, num_joints)`` torch tensor in fabric's public order.
        :returns: ``(B, num_joints_full)`` torch tensor in
                  ``full_joint_names`` order. For non-mimic robots this is
                  a no-op (returns ``q`` unchanged).

        Algebra: ``q_full = q @ T^T + b`` where ``T`` is ``(num_full,
        num_indep)``, ``T[i, j] = 1`` if full-i is the independent joint at
        fabric index j, ``T[i, j] = mult`` if full-i is a mimic whose
        master is fabric index j; ``b[i] = offset`` for mimic rows, 0
        otherwise. The FK taskmaps use the same matrix for q expansion
        and compress full-DOF Jacobians as ``J_indep = J_full @ T``.
        """
        if not self._mimic_info or not self._mimic_info.get("has_mimics"):
            return q
        T, b = self._get_or_build_expand_matrix(q.device, q.dtype)
        return q @ T.t() + b

    def _get_or_build_expand_matrix(self, device, dtype):
        if (getattr(self, "_expand_T", None) is not None
                and self._expand_T.device == device
                and self._expand_T.dtype == dtype):
            return self._expand_T, self._expand_b
        # Build (num_full, num_indep) matrix from _mimic_info. Row order is
        # the fabric's own ``full_joint_names``; this matches the order the
        # downstream visualizer/articulation should consume (passed to it
        # via ``full_joint_names``).
        info = self._mimic_info
        full_names = info["full_joint_names"]
        indep_name_to_idx = {n: i for i, n in enumerate(info["indep_joint_names"])}
        mimics_raw = info.get("mimics_raw", {})
        num_full = info["num_full"]
        num_indep = info["num_indep"]
        T = torch.zeros((num_full, num_indep), dtype=dtype, device=device)
        b = torch.zeros((num_full,), dtype=dtype, device=device)
        for full_idx, jname in enumerate(full_names):
            if jname in mimics_raw:
                m = mimics_raw[jname]
                T[full_idx, indep_name_to_idx[m["master"]]] = m["multiplier"]
                b[full_idx] = m["offset"]
            else:
                T[full_idx, indep_name_to_idx[jname]] = 1.0
        self._expand_T = T
        self._expand_b = b
        return T, b


    def _partition_mimic_joints(self, urdf_path, mimics_raw=None):
        """Detect <mimic> joints, then re-bin the fabric's joint
        bookkeeping so:
          - self._num_joints (= public cspace dim) counts INDEPENDENT joints only
          - self.joint_names contains only the independent joint names (kept in
            their original order, mimics removed)
          - self._joint_child_links matches
          - self._link_to_cspace_index points each link to its independent
            slot — including mimic links, which now point to their MASTER's
            independent slot (since the mimic shares the master DOF)
          - self._mimic_info holds the full bookkeeping so taskmaps can build
            an expand-matrix between fabric-public q and kinematics-full q.

        For URDFs with NO <mimic> tags this is a strict no-op (num_indep ==
        num_full and the maps are identity).
        """
        # Snapshot the pre-partition (full) state.
        full_joint_names = list(self.joint_names)
        full_joint_child_links = list(self._joint_child_links)
        num_full = self._num_joints
        full_link_to_cspace = dict(self._link_to_cspace_index)
        # Keep the joints_meta list — it's parallel to joint_names.
        full_joints_meta = list(self.joints_meta) if self.joints_meta else None

        # Mimic table: provided by the caller (USD path -- baked into the asset
        # and read by the parser) or parsed from the URDF (legacy URDF path).
        if mimics_raw is None:
            mimics_raw = self._parse_urdf_mimics(urdf_path)

        # Resolve master joint names → full indices. Discard any mimic
        # whose master isn't a known actuated joint (defensive).
        full_idx_to_mimic = {}
        for full_idx, jname in enumerate(full_joint_names):
            if jname not in mimics_raw:
                continue
            mraw = mimics_raw[jname]
            try:
                master_full_idx = full_joint_names.index(mraw["master"])
            except ValueError:
                continue
            full_idx_to_mimic[full_idx] = {
                "master_full_idx": master_full_idx,
                "multiplier": mraw["multiplier"],
                "offset": mraw["offset"],
            }
        has_mimics = len(full_idx_to_mimic) > 0

        # Build full_to_indep mapping. Independent joints get a new
        # consecutive index; mimic joints get -1 (no public slot of their own).
        full_to_indep = [-1] * num_full
        indep_to_full = []
        indep_names = []
        indep_child_links = []
        indep_meta = []
        for full_idx, jname in enumerate(full_joint_names):
            if full_idx in full_idx_to_mimic:
                continue
            new_indep_idx = len(indep_to_full)
            full_to_indep[full_idx] = new_indep_idx
            indep_to_full.append(full_idx)
            indep_names.append(jname)
            indep_child_links.append(full_joint_child_links[full_idx])
            if full_joints_meta is not None:
                indep_meta.append(full_joints_meta[full_idx])

        # Rewrite the fabric's public-facing joint bookkeeping. Mimics
        # collapse onto their master's independent slot in link→cspace.
        self._num_joints = len(indep_names)
        self.joint_names = indep_names
        self._joint_child_links = indep_child_links
        if full_joints_meta is not None:
            self.joints_meta = indep_meta

        new_link_to_cspace = {}
        for link, full_cspace_idx in full_link_to_cspace.items():
            if 0 <= full_cspace_idx < num_full:
                if full_cspace_idx in full_idx_to_mimic:
                    master_full_idx = full_idx_to_mimic[full_cspace_idx]["master_full_idx"]
                    new_link_to_cspace[link] = full_to_indep[master_full_idx]
                else:
                    new_link_to_cspace[link] = full_to_indep[full_cspace_idx]
        self._link_to_cspace_index = new_link_to_cspace

        # Stash the full bookkeeping so taskmaps can build the expand
        # matrix between fabric-public q (indep) and kinematics-full q.
        self._mimic_info = {
            "has_mimics": has_mimics,
            "num_full": num_full,
            "num_indep": self._num_joints,
            "full_joint_names": full_joint_names,
            "indep_joint_names": list(indep_names),
            "full_to_indep": full_to_indep,
            "indep_to_full": indep_to_full,
            "mimics_full_idx": full_idx_to_mimic,
            "mimics_raw": mimics_raw,
        }

    def _parse_urdf_mimics(self, urdf_path):
        """Parse <mimic> tags from a URDF file. Returns
            dict[joint_name] = {"master": str, "multiplier": float, "offset": float}
        Strips XML comments first so URDFs with "--" inside comment text don't blow up.
        """
        import re as _re
        import xml.etree.ElementTree as _ET
        try:
            with open(urdf_path) as f:
                text = f.read()
        except OSError:
            return {}
        text = _re.sub(r"<!--.*?-->", "", text, flags=_re.DOTALL)
        try:
            root = _ET.fromstring(text)
        except _ET.ParseError:
            return {}
        mimics = {}
        for j in root.findall("joint"):
            m = j.find("mimic")
            if m is None:
                continue
            mimics[j.attrib["name"]] = {
                "master": m.attrib["joint"],
                "multiplier": float(m.attrib.get("multiplier", "1")),
                "offset": float(m.attrib.get("offset", "0")),
            }
        return mimics

    def load_robot(self, robot_dir_name=None, robot_name=None, batch_size=None,
                   kinematics_source="urdf", *, asset_tree: str, include_collisions: bool = True):
        """
        Loads the robot model and kinematics.
        -----------------------------
        @param robot_name: name of robot (should be same as folder name and usd name)
        @param asset_tree: explicitly bound tree containing the robot assets.
        @param batch_size: size of the batch
        @param include_collisions: include collision and visual geometry in self.model.
            False requires Newton and preserves authored inertials, but cannot infer
            missing mass/inertia from geometry. The model is still finalized.
        @param kinematics_source: source asset type, either "urdf" or "usd".
            GlobalFabric selects the source declared by its robot config.
        """
        if not include_collisions and not HAS_NEWTON:
            raise ValueError("include_collisions=False requires the Newton importer")
        if robot_dir_name is not None:
            self.batch_size = batch_size

            # Load the robot.
            builder = ModelBuilder()

            kinematics_source = kinematics_source.lower()
            if kinematics_source == "usd":
                robot_model_filename = get_robot_usd_path(asset_tree, robot_dir_name, robot_name)
                is_usd_model = True
            elif kinematics_source == "urdf":
                robot_model_filename = get_robot_urdf_path(asset_tree, robot_dir_name, robot_name)
                is_usd_model = False
            else:
                raise ValueError(
                    f"Unsupported kinematics_source {kinematics_source!r}; "
                    "expected 'urdf' or 'usd'.")
            self.urdf_path = robot_model_filename
            initial_rotation = wp.quat(0., 0., 0., 1.)
            initial_position = wp.vec3(0., 0., 0.)
            initial_transform = wp.transform(initial_position, initial_rotation)

            if is_usd_model:
                print('importing robot (usd kinematics)')
                from dataclasses import dataclass

                from fabrics_sim.prod.import_usd import parse_usd_annotated

                @dataclass
                class FabricJointMeta:
                    name: str
                    joint_type: str
                    upper_limit: float
                    lower_limit: float

                info = parse_usd_annotated(
                    robot_model_filename, builder, initial_transform,
                    include_collisions=False,
                    base_fixture_variant=getattr(
                        self, "_kinematics_base_fixture_variant", None),
                    usd_variants=getattr(
                        self, "_kinematics_usd_variants", None))

                self._usd_collision_spheres = info.collision_spheres
                self._num_joints = len(info.cspace_names)
                self.joint_names = list(info.cspace_names)
                link_by_index = {
                    index: name for name, index in info.link_index_map.items()
                }
                self._joint_child_links = [
                    link_by_index[index] for index in info.cspace2link
                ]
                self._link_to_cspace_index = {
                    link: info.link2cspace[index]
                    for link, index in info.link_index_map.items()
                    if 0 <= info.link2cspace[index]
                }
                cspace_joint_types = getattr(
                    info, "cspace_joint_types",
                    ["revolute"] * len(info.cspace_names))
                self.joints_meta = [
                    FabricJointMeta(
                        name=name,
                        joint_type=joint_type,
                        lower_limit=limits[0],
                        upper_limit=limits[1],
                    )
                    for name, joint_type, limits in zip(
                        info.cspace_names,
                        cspace_joint_types,
                        info.cspace_joint_limits,
                    )
                ]
                self._children_map = getattr(info, "children_map", {})
                self._parent_map = getattr(info, "parent_map", {})
                self._joint_type_map = getattr(info, "joint_type_map", {})
                # Re-bin mimic joints carried in the USD (fabrics:mimic*). Empty
                # mimic table -> strict no-op (independent == full).
                self._partition_mimic_joints(
                    None, mimics_raw=getattr(info, "mimics_raw", {}) or {})

            elif HAS_NEWTON:
                # Newton path: extract joint metadata from ModelBuilder
                print('importing robot (newton)')
                if include_collisions:
                    parse_urdf(robot_model_filename, builder, initial_transform)
                else:
                    from fabrics_sim.prod.import_urdf import parse_urdf_annotated

                    parse_urdf_annotated(
                        robot_model_filename, builder, initial_transform, include_collisions=False
                    )

                from dataclasses import dataclass

                @dataclass
                class FabricJointMeta:
                    name: str
                    joint_type: str
                    upper_limit: float
                    lower_limit: float

                from fabrics_sim.utils.warp_compat import (
                    JOINT_FIXED,
                    JOINT_PRISMATIC,
                    JOINT_REVOLUTE,
                )

                self._num_joints = 0
                self._joint_child_links = []
                dof_index = 0

                # Build link-to-actuated-joint-index map by walking the kinematic tree.
                # For each link, stores the cspace index of its nearest actuated ancestor.
                self._link_to_cspace_index = {}
                prefix = None

                for i in range(len(builder.joint_type)):
                    jlabel = builder.joint_label[i]
                    if '/' in jlabel:
                        prefix = jlabel.split('/', 1)[0]
                        jlabel = jlabel.split('/', 1)[1]

                    child_body = builder.joint_child[i]
                    child_label = builder.body_label[child_body]
                    if '/' in child_label:
                        child_label = child_label.split('/', 1)[1]

                    if builder.joint_type[i] in (JOINT_REVOLUTE, JOINT_PRISMATIC):
                        jtype_str = 'revolute' if builder.joint_type[i] == JOINT_REVOLUTE else 'prismatic'
                        cspace_idx = self._num_joints
                        self._num_joints += 1
                        self.joint_names.append(jlabel)
                        self._joint_child_links.append(child_label)
                        self._link_to_cspace_index[child_label] = cspace_idx
                        self.joints_meta.append(FabricJointMeta(
                            name=jlabel,
                            joint_type=jtype_str,
                            upper_limit=builder.joint_limit_upper[dof_index],
                            lower_limit=builder.joint_limit_lower[dof_index],
                        ))
                        dof_index += 1
                # Multi-pass: propagate through fixed joints until no new mappings
                changed = True
                while changed:
                    changed = False
                    for i in range(len(builder.joint_type)):
                        if builder.joint_type[i] == JOINT_FIXED:
                            child_body = builder.joint_child[i]
                            child_label = builder.body_label[child_body]
                            if '/' in child_label:
                                child_label = child_label.split('/', 1)[1]
                            if child_label not in self._link_to_cspace_index:
                                parent_body = builder.joint_parent[i]
                                if parent_body >= 0:
                                    parent_label = builder.body_label[parent_body]
                                    if '/' in parent_label:
                                        parent_label = parent_label.split('/', 1)[1]
                                    if parent_label in self._link_to_cspace_index:
                                        self._link_to_cspace_index[child_label] = \
                                            self._link_to_cspace_index[parent_label]
                                        changed = True
                # Mimic partitioning (Newton path). For URDFs with no <mimic>
                # tags this is a no-op (num_full == num_indep); for URDFs
                # with mimics this collapses each mimic joint's cspace slot
                # onto its master's slot. See [[mimic_joints]] for the
                # full algebra.
                self._partition_mimic_joints(robot_model_filename)
            else:
                # Legacy path: use urdfpy for joint metadata.
                # Use depth-first traversal to match the ordering used by
                # parse_urdf_annotated / Kinematics (avoids _q_reorder).
                from urdfpy import URDF

                from fabrics_sim.prod.import_urdf import KinematicTree

                self.urdfpy_robot = URDF.load(robot_model_filename)
                joints = KinematicTree(self.urdfpy_robot).get_depth_first_joints()
                self._num_joints = 0
                self._joint_child_links = []
                self._link_to_cspace_index = {}
                # First pass: map actuated joints (revolute + prismatic)
                for joint in joints:
                    if joint.joint_type in ('revolute', 'continuous', 'prismatic'):
                        cspace_idx = self._num_joints
                        self._num_joints += 1
                        self._joint_child_links.append(joint.child)
                        self.joint_names.append(joint.name)
                        self._link_to_cspace_index[joint.child] = cspace_idx

                # Multi-pass: propagate through fixed joints until no new mappings
                changed = True
                while changed:
                    changed = False
                    for joint in joints:
                        if joint.joint_type == 'fixed':
                            if joint.parent in self._link_to_cspace_index \
                                    and joint.child not in self._link_to_cspace_index:
                                self._link_to_cspace_index[joint.child] = \
                                    self._link_to_cspace_index[joint.parent]
                                changed = True

                # Mimic partitioning (urdfpy path). Same purpose as the
                # Newton-path call above.
                self._partition_mimic_joints(robot_model_filename)

                print('importing robot')
                parse_urdf(robot_model_filename, builder, initial_transform)

            print('finalizing model')
            self.model = builder.finalize(device=self.device)
            self.model.ground = True

        # Allocate memeory for scaled accelerations
        self.allocate_scaled_accel()

        # Pre-allocate some tensors
        self.root_metrics = torch.zeros(self.batch_size, self._num_joints, self._num_joints, device=self.device)
        self.root_geometric_forces = torch.zeros(self.batch_size, self._num_joints, device=self.device)
        self.root_potential_forces = torch.zeros(self.batch_size, self._num_joints, device=self.device)
        self.root_energy_metrics = torch.zeros(self.batch_size, self._num_joints, self._num_joints, device=self.device)
        self.root_energy_forces = torch.zeros(self.batch_size, self._num_joints, device=self.device)
        self.energies = torch.zeros(self.batch_size, 1, device=self.device)


        self.metric_inv = torch.zeros(self.batch_size, self._num_joints, self._num_joints, device=self.device)
        # Joint-target fabrics have diagonal metrics and need no factorization
        # workspace. Keep the optional scratch attributes explicit.
        if self.inverse_impl == "diagonal":
            self.inverse_scratch = None
            self.L = self.U = self.L_inv = self.U_inv = self.D = None
            self._inverse_bufs = {}
            return
        # Preallocated scratch for the selectable graph-safe inverse
        # (math_utils.inverse_metric). 'scratch' -> gauss_jordan; L/L_inv ->
        # cholesky; L/L_inv/D -> ldlt; L/U/L_inv/U_inv/D -> ldu. All allocated
        # once so the captured graph reads fixed addresses.
        n = self._num_joints
        self.inverse_scratch = torch.zeros(self.batch_size, n, n, device=self.device)
        self.L = torch.zeros(self.batch_size, n, n, device=self.device)
        self.U = torch.zeros(self.batch_size, n, n, device=self.device)
        self.L_inv = torch.zeros(self.batch_size, n, n, device=self.device)
        self.U_inv = torch.zeros(self.batch_size, n, n, device=self.device)
        self.D = torch.zeros(self.batch_size, n, device=self.device)
        self._inverse_bufs = {"L": self.L, "U": self.U, "L_inv": self.L_inv,
                              "U_inv": self.U_inv, "D": self.D,
                              "scratch": self.inverse_scratch}
