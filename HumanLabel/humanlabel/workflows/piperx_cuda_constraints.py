"""CUDA quadratic proposals and hard joint constraints for arm trajectories."""

import math

import torch
import torch.nn.functional as F


def _velocity(q):
    return q[1:] - q[:-1]


def _acceleration(q):
    return _velocity(_velocity(q))


class _BlockBandFactor:
    """Factor the path system with parallel cyclic reduction on device.

    Grouping pairs of adjacent frames makes the pentadiagonal system
    block tridiagonal. Each reduction doubles the stride between the
    remaining off-diagonal blocks, which keeps the solve batched.
    """

    def __init__(self, gram, angle_weight, speed_weight, accel_weight):
        self.frames, self.dof = gram.shape[:2]
        padded = self.frames % 2
        identity = torch.eye(self.dof, device=gram.device, dtype=gram.dtype)
        diagonal = gram + angle_weight * identity
        if self.frames > 1:
            edge = gram.new_full((self.frames - 1,), speed_weight)
            diagonal = diagonal + (F.pad(edge, (1, 0)) + F.pad(edge, (0, 1)))[:, None, None] * identity
            first = -edge
        else:
            first = gram.new_zeros(0)
        if self.frames > 2:
            second = gram.new_full((self.frames - 2,), accel_weight)
            diagonal = (
                diagonal
                + (F.pad(second, (2, 0)) + 4 * F.pad(second, (1, 1)) + F.pad(second, (0, 2)))[:, None, None]
                * identity
            )
            first = first - 2 * (F.pad(second, (1, 0)) + F.pad(second, (0, 1)))
        else:
            second = gram.new_zeros(0)
        if padded:
            diagonal = torch.cat((diagonal, identity[None]), dim=0)
            first = F.pad(first, (0, 1))
            if self.frames > 1:
                second = F.pad(second, (0, 1))

        def block(top_left, top_right, bottom_left, bottom_right):
            top = torch.cat((top_left, top_right), dim=2)
            bottom = torch.cat((bottom_left, bottom_right), dim=2)
            return torch.cat((top, bottom), dim=1)

        inside = first[::2, None, None] * identity
        diagonal = block(diagonal[::2], inside, inside, diagonal[1::2])
        n = diagonal.shape[0]
        left_link = first[1::2, None, None] * identity
        upper = block(
            second[::2, None, None] * identity,
            torch.zeros_like(left_link),
            left_link,
            second[1::2, None, None] * identity,
        )
        upper = F.pad(upper, (0, 0, 0, 0, 0, 1))
        lower = upper.roll(1, dims=0).transpose(-1, -2)
        self.reductions = []
        stride = 1
        while stride < n:
            inverse = torch.linalg.inv_ex(diagonal).inverse
            to_left = lower @ inverse.roll(stride, dims=0)
            to_right = upper @ inverse.roll(-stride, dims=0)
            self.reductions.append((stride, to_left, to_right))
            diagonal = (
                diagonal - to_left @ upper.roll(stride, dims=0) - to_right @ lower.roll(-stride, dims=0)
            )
            lower, upper = -to_left @ lower.roll(stride, dims=0), -to_right @ upper.roll(-stride, dims=0)
            stride *= 2
        self.inverse_diagonal = torch.linalg.inv_ex(diagonal).inverse

    def solve(self, rhs):
        rhs = F.pad(rhs, (0, 0, 0, self.frames % 2)).reshape(-1, 2 * self.dof, 1)
        for stride, to_left, to_right in self.reductions:
            rhs = rhs - to_left @ rhs.roll(stride, dims=0) - to_right @ rhs.roll(-stride, dims=0)
        return (self.inverse_diagonal @ rhs).reshape(-1, self.dof)[: self.frames]


class CudaTrajectoryProjector:
    """Project joint angles onto angle, velocity and acceleration boxes.

    The ADMM linear solve uses the cosine basis of the path Laplacian
    and a rank-two correction for the two unconstrained boundary rows.
    All trajectory data, iteration state and feasibility repairs stay
    on the input tensors' device.
    """

    def __init__(self, low, high, step, acceleration, frame_count, *, iterations=64):
        acceleration = torch.as_tensor(acceleration, device=low.device, dtype=low.dtype)
        self.count = frame_count
        self.iterations = iterations
        self.angle_penalty = 1.0
        self.speed_penalty = 8.0 if frame_count > 1 else 0.0
        self.accel_penalty = 24.0 if frame_count > 2 else 0.0
        epsilon = low.new_tensor(1e-5)
        if frame_count < 1:
            raise ValueError("Expected at least one trajectory frame")
        angle_margin = torch.minimum((high - low) * 0.01, epsilon)
        self.angle_low, self.angle_high = low + angle_margin, high - angle_margin
        self.speed_limit = step - torch.minimum(step * 0.01, epsilon)
        self.accel_limit = acceleration - torch.minimum(acceleration * 0.01, epsilon)
        modes = torch.arange(frame_count, dtype=low.dtype, device=low.device)
        angle = modes * (math.pi / (2 * frame_count))
        self.phase = torch.polar(torch.ones_like(angle), -angle)[:, None]
        laplacian = 4 * angle.sin().square()
        self.inverse_diag = (
            (1 + self.angle_penalty)
            + self.speed_penalty * laplacian
            + self.accel_penalty * laplacian.square()
        ).reciprocal()[:, None]
        if self.accel_penalty:
            boundary = low.new_zeros((frame_count, 2))
            boundary[0, 0], boundary[1, 0] = 1.0, -1.0
            boundary[-1, 1], boundary[-2, 1] = 1.0, -1.0
            solved = self._spectral_solve(boundary)
            a = 1 - self.accel_penalty * (solved[0, 0] - solved[1, 0])
            b = -self.accel_penalty * (solved[0, 1] - solved[1, 1])
            c = -self.accel_penalty * (solved[-1, 0] - solved[-2, 0])
            d = 1 - self.accel_penalty * (solved[-1, 1] - solved[-2, 1])
            scale = self.accel_penalty / (a * d - b * c)
            self.boundary_left = (d * solved[:, :1] - c * solved[:, 1:]) * scale
            self.boundary_right = (-b * solved[:, :1] + a * solved[:, 1:]) * scale

    def _spectral_solve(self, rhs):
        reflected = torch.cat((rhs, rhs.flip(0)), dim=0)
        spectrum = torch.fft.rfft(reflected, dim=0)
        transformed = (spectrum[:-1] * self.phase).real * self.inverse_diag
        spectrum = F.pad(transformed * self.phase.conj(), (0, 0, 0, 1))
        return torch.fft.irfft(spectrum, n=2 * self.count, dim=0)[: self.count]

    def _solve(self, rhs):
        solved = self._spectral_solve(rhs)
        if self.accel_penalty:
            solved = (
                solved
                + self.boundary_left * (solved[0] - solved[1])
                + self.boundary_right * (solved[-1] - solved[-2])
            )
        return solved

    @staticmethod
    def _over_relax_and_clip(current, projected, dual, low, high):
        relaxed = 1.6 * current - 0.6 * projected
        trial = relaxed + dual
        clipped = torch.clamp(trial, min=low, max=high)
        return clipped, trial - clipped

    @staticmethod
    def _fraction(reference, desired, low, high):
        change = desired - reference
        # Evaluate only ratios for constraints the proposed endpoint violates.
        allowed = torch.where(desired > high, (high - reference) / change, 1.0)
        allowed = torch.where(desired < low, (low - reference) / change, allowed)
        return allowed.amin(dim=0).clamp(0.0, 1.0)

    def _feasible(self, q, reference, low, high):
        # Two candidate origins keep numerical backoff local to each affected
        # joint. An interior constant avoids stalling on an active constraint.
        constant = q.mean(dim=0).clamp(min=low, max=high).expand_as(q)
        origins = (constant,) if reference is None else (reference, constant)
        candidates = []
        for base in origins:
            fraction = self._fraction(base, q, low, high)
            if self.speed_penalty:
                fraction = torch.minimum(
                    fraction,
                    self._fraction(_velocity(base), _velocity(q), -self.speed_limit, self.speed_limit),
                )
            if self.accel_penalty:
                fraction = torch.minimum(
                    fraction,
                    self._fraction(
                        _acceleration(base), _acceleration(q), -self.accel_limit, self.accel_limit
                    ),
                )
            candidates.append(torch.lerp(base, q, fraction))
        if len(candidates) == 1:
            return candidates[0]
        close = (candidates[0] - q).square().sum(0) <= (candidates[1] - q).square().sum(0)
        return torch.where(close, candidates[0], candidates[1])

    def _admm(self, initial, constant, solve, low, high, penalties, iterations):
        angle_penalty, speed_penalty, accel_penalty = penalties
        angle = initial.clamp(min=low, max=high)
        speed = _velocity(initial).clamp(min=-self.speed_limit, max=self.speed_limit)
        accel = _acceleration(initial).clamp(min=-self.accel_limit, max=self.accel_limit)
        angle_dual, speed_dual, accel_dual = map(torch.zeros_like, (angle, speed, accel))
        solved = initial
        for _ in range(iterations):
            rhs = constant + angle_penalty * (angle - angle_dual)
            if speed_penalty:
                edge = speed - speed_dual
                rhs = rhs + speed_penalty * (F.pad(edge, (0, 0, 1, 0)) - F.pad(edge, (0, 0, 0, 1)))
            if accel_penalty:
                curvature = accel - accel_dual
                adjoint = (
                    F.pad(curvature, (0, 0, 2, 0))
                    - 2 * F.pad(curvature, (0, 0, 1, 1))
                    + F.pad(curvature, (0, 0, 0, 2))
                )
                rhs = rhs + accel_penalty * adjoint
            solved = solve(rhs)
            angle, angle_dual = self._over_relax_and_clip(solved, angle, angle_dual, low, high)
            if speed_penalty:
                speed, speed_dual = self._over_relax_and_clip(
                    _velocity(solved), speed, speed_dual, -self.speed_limit, self.speed_limit
                )
            if accel_penalty:
                accel, accel_dual = self._over_relax_and_clip(
                    _acceleration(solved), accel, accel_dual, -self.accel_limit, self.accel_limit
                )
        return solved

    @torch.no_grad()
    def project(self, q, *, feasible_reference=None, iterations=None):
        if q.ndim != 2 or q.shape != (self.count, self.angle_low.numel()):
            raise ValueError("Joint trajectory shape must match the projector")
        if self.count == 1:
            return q.clamp(min=self.angle_low, max=self.angle_high)
        penalties = self.angle_penalty, self.speed_penalty, self.accel_penalty
        count = self.iterations if iterations is None else iterations
        solved = self._admm(q, q, self._solve, self.angle_low, self.angle_high, penalties, count)
        return self._feasible(solved, feasible_reference, self.angle_low, self.angle_high)

    @torch.no_grad()
    def quadratic_proposal(self, current, gram, target_gradient, *, trust=0.30, iterations=96):
        """Propose absolute joints from the batched Gauss–Newton QP.

        Supply a damped `gram` and the residual-only `target_gradient`.
        The solver adds the temporal penalties. Project the proposal
        before accepting it because ADMM is stopped after a fixed count.
        """
        angle_penalty = 0.003
        speed_penalty = 0.025 if self.count > 1 else 0.0
        accel_penalty = 0.060 if self.count > 2 else 0.0
        factored = _BlockBandFactor(
            gram,
            angle_penalty,
            speed_penalty + 0.016**2,
            accel_penalty + 0.12**2,
        )
        rhs = (gram @ current[:, :, None])[:, :, 0] - target_gradient
        low = torch.maximum(self.angle_low, current - trust)
        high = torch.minimum(self.angle_high, current + trust)
        penalties = angle_penalty, speed_penalty, accel_penalty
        return self._admm(current, rhs, factored.solve, low, high, penalties, iterations)
