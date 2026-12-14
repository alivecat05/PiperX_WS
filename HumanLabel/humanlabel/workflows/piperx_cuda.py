"""Batched CUDA IK and constrained trajectory fitting for calibrated Piper X actions."""

import torch

from humanlabel.workflows.piperx_cuda_constraints import CudaTrajectoryProjector
from humanlabel.workflows.piperx_cuda_objective import (
    CudaGraspObjective,
    trajectory_cost,
)

ACCELERATION_WEIGHT = 0.12**2


class CudaGraspPath:
    def __init__(
        self,
        arm,
        offset,
        positions,
        rotations,
        width,
        fps,
        rotation_scale,
        *,
        crossbar_offset,
        crossbar_points,
        tip_span,
        opening,
        crossbar_half_span,
        max_acceleration,
    ):
        self.arm = arm
        self.objective = CudaGraspObjective(
            positions,
            rotations,
            width,
            offset,
            rotation_scale,
            crossbar_offset=crossbar_offset,
            crossbar_points=crossbar_points,
            tip_span=tip_span,
            opening=opening,
            crossbar_half_span=crossbar_half_span,
            device=arm.device,
            dtype=arm.dtype,
        )
        self.step_limit = arm.speed_limits / fps
        self.acceleration_limit = max_acceleration / fps**2
        self.projector = CudaTrajectoryProjector(
            arm.low,
            arm.high,
            self.step_limit,
            self.acceleration_limit,
            len(positions),
        )
        self.eye = torch.eye(6, device=arm.device, dtype=arm.dtype)

    def evaluate(self, q, frame_slice=None, branch=None):
        return self.objective.evaluate(*self.arm.evaluate(q), frame_slice=frame_slice, branch=branch)

    def normal_equations(self, residual, jacobian):
        transposed = jacobian.transpose(-1, -2)
        return transposed @ jacobian, (transposed @ residual.unsqueeze(-1)).squeeze(-1)

    def refine_candidates(self, seeds, frames, branch):
        q = seeds.expand(frames.stop - frames.start, -1, -1).contiguous()
        residual, jacobian = self.evaluate(q, frames, branch)
        cost = residual.square().sum(dim=-1)
        damping = torch.full_like(cost, 3e-4)
        for _ in range(36):
            hessian, gradient = self.normal_equations(residual, jacobian)
            frozen = ((q <= self.arm.low + 1e-6) & (gradient > 0)) | (
                (q >= self.arm.high - 1e-6) & (gradient < 0)
            )
            free = (~frozen).to(q.dtype)
            hessian = hessian * free.unsqueeze(-1) * free.unsqueeze(-2)
            hessian = hessian + (damping[..., None, None] + frozen[..., None]) * self.eye
            step, _ = torch.linalg.solve_ex(hessian, -(gradient * free).unsqueeze(-1))
            step = step.squeeze(-1).clamp(-0.35, 0.35)
            candidate = (q + step).clamp(self.arm.low, self.arm.high)
            new_residual, new_jacobian = self.evaluate(candidate, frames, branch)
            next_cost = new_residual.square().sum(dim=-1)
            accepted = next_cost < cost
            q = torch.where(accepted[..., None], candidate, q)
            cost = torch.where(accepted, next_cost, cost)
            residual = torch.where(accepted[..., None], new_residual, residual)
            jacobian = torch.where(accepted[..., None, None], new_jacobian, jacobian)
            damping = torch.where(accepted, damping * 0.55, damping * 4).clamp(1e-7, 1e2)
        return q, cost / 2

    def distinct(self, q, costs, count):
        selected, scores = [], []
        for _ in range(count):
            index = costs.argmin(dim=1, keepdim=True)
            candidate = q.gather(1, index[..., None].expand(-1, -1, 6))
            selected.append(candidate)
            scores.append(costs.gather(1, index))
            duplicates = (q - candidate).square().sum(dim=-1) < 0.025**2
            costs = costs.masked_fill(duplicates, torch.inf)
        return torch.cat(selected, dim=1), torch.cat(scores, dim=1)

    def initial_paths(self):
        generator = torch.Generator(device=self.arm.device).manual_seed(2391)
        fractions = torch.rand((15, 6), generator=generator, device=self.arm.device, dtype=self.arm.dtype)
        fractions = torch.cat((fractions.new_full((1, 6), 0.5), fractions))
        seeds = self.arm.low + fractions * (self.arm.high - self.arm.low)
        branch = torch.arange(2, device=self.arm.device).repeat_interleave(len(seeds))
        chunks = []
        for start in range(0, len(self.objective.positions), 512):
            frames = slice(start, min(start + 512, len(self.objective.positions)))
            candidates, cost = self.refine_candidates(seeds.repeat(2, 1), frames, branch)
            chunks.append(
                [
                    self.distinct(q, score, 4)
                    for q, score in zip(candidates.chunk(2, dim=1), cost.chunk(2, dim=1))
                ]
            )
        candidates = torch.cat([torch.cat([q for q, _ in group], dim=1) for group in chunks])
        costs = torch.cat([torch.cat([v for _, v in group], dim=1) for group in chunks])
        return self.continuous_path(candidates, costs)

    def continuous_path(self, candidates, costs):
        change = candidates[1:, None, :, :] - candidates[:-1, :, None, :]
        excess = (change.abs() - self.step_limit).clamp_min(0)
        transitions = (0.016**2 * change.square() + 0.10**2 * excess.square()).sum(dim=-1) / 2
        total = costs[0]
        velocity = torch.zeros_like(candidates[0])
        parents = []
        indices = torch.arange(candidates.shape[1], device=candidates.device)
        for delta, transition, cost in zip(change, transitions, costs[1:]):
            acceleration = delta - velocity[:, None]
            excess = (acceleration.abs() - self.acceleration_limit).clamp_min(0)
            options = (
                total[:, None]
                + transition
                + (ACCELERATION_WEIGHT * (acceleration.square() + excess.square())).sum(dim=-1) / 2
            )
            best, parent = options.min(dim=0)
            parents.append(parent)
            velocity = delta[parent, indices]
            total = cost + best
        index = total.argmin().view(1)
        selected = [candidates[-1].index_select(0, index)]
        for frame, parent in zip(reversed(candidates[:-1]), reversed(parents)):
            index = parent.index_select(0, index)
            selected.append(frame.index_select(0, index))
        return torch.cat(selected[::-1], dim=0)

    def optimize(self, initial, iterations=48):
        q = self.projector.project(initial, iterations=256)
        residual, jacobian = self.evaluate(q)
        cost = trajectory_cost(q, residual)
        damping = 3e-4
        scales = q.new_tensor([1.0, 0.5, 0.25, 0.125])
        for _ in range(iterations):
            hessian, gradient = self.normal_equations(residual, jacobian)
            proposal = self.projector.quadratic_proposal(q, hessian + damping * self.eye, gradient)
            feasible = self.projector.project(proposal, feasible_reference=q, iterations=96)
            candidates = q[:, None] + scales[None, :, None] * (feasible - q)[:, None]
            trial_residual, trial_jacobian = self.evaluate(candidates)
            trial_cost = trajectory_cost(candidates, trial_residual)
            trial_cost = trial_cost.masked_fill(~torch.isfinite(trial_cost), torch.inf)
            best, index = trial_cost.min(dim=0)
            improvement = float(cost - best)
            if improvement <= 0:
                damping *= 4
                if damping > 10:
                    break
                continue
            q = candidates.index_select(1, index.view(1)).squeeze(1)
            residual = trial_residual.index_select(1, index.view(1)).squeeze(1)
            jacobian = trial_jacobian.index_select(1, index.view(1)).squeeze(1)
            cost = best
            damping = max(1e-6, damping * 0.6)
            if improvement < 1e-8:
                break
        return q, cost

    @torch.inference_mode()
    def solve(self):
        joints, _ = self.optimize(self.initial_paths())
        position, rotation = self.arm.evaluate_pose(joints)
        return joints.cpu().numpy(), position.cpu().numpy(), rotation.cpu().numpy()
