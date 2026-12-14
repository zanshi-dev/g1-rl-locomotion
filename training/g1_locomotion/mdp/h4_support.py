"""H4 online support proxy, independent of native-frequency gait acceptance."""

import torch

SUPPORT = dict(enter_n=20., leave_n=5., min_samples=3, window=40, balance_target=.20, progress_target=.50)


class SupportWindow:
    """One batched score per control step with logical per-environment ring resets."""

    def __init__(self, num_envs, device, *, enter_n, leave_n, min_samples, window, balance_target, progress_target):
        self.enter_n = enter_n
        self.leave_n = leave_n
        self.min_samples = min_samples
        self.window = window
        self.balance_target = balance_target
        self.progress_target = progress_target
        with torch.inference_mode(False):
            self.contacts = torch.zeros((num_envs, 2), dtype=torch.bool, device=device)
            self.consecutive = torch.zeros((num_envs, 2), dtype=torch.long, device=device)
            self.age = torch.zeros(num_envs, dtype=torch.long, device=device)
            self.serial = torch.zeros_like(self.age)
            self.command = torch.zeros((num_envs, 3), device=device)
            self.ring = torch.zeros((window, num_envs, 3), device=device, dtype=torch.float32)
            self.total = torch.zeros_like(self.ring[0])
            self.score = torch.zeros(num_envs, device=device)
        self.slot = 0
        self.last_step = None

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.contacts[ids] = False
        self.consecutive[ids] = 0
        self.age[ids] = 0
        self.total[ids] = 0.
        self.score[ids] = 0.

    def advance(self, step, force_z, velocity, command, pure, serial):
        if step == self.last_step:
            return self.score
        self.last_step = step

        changed = (serial != self.serial) | (command != self.command).any(dim=1)
        self.serial.copy_(serial)
        self.command.copy_(command)
        keep = ~changed[:, None]
        # 逻辑清环：自重置起未满 40 步时不减去该槽旧值，无需清写整个缓冲。
        self.age.masked_fill_(changed, 0)
        self.total.mul_(keep)
        self.consecutive.mul_(keep)
        forces = force_z.clamp_min(0.)
        was_on = self.contacts & keep
        self.contacts.copy_(torch.where(was_on, forces > self.leave_n, forces >= self.enter_n))
        single = self.contacts & ~self.contacts.flip(dims=(1,))
        self.consecutive.copy_((self.consecutive + 1).clamp_max_(self.min_samples) * single)

        axes = command != 0.
        valid = pure & (axes.sum(dim=1) == 1)
        measured = axes & valid[:, None]
        ratio = (velocity.masked_fill(~measured, 0.) / command.masked_fill(~measured, 1.)).sum(dim=1)
        sample = torch.cat(((self.consecutive >= self.min_samples) & valid[:, None], ratio[:, None]), dim=1)
        previous = self.ring[self.slot]
        self.total.sub_(previous * (self.age == self.window)[:, None]).add_(sample)
        previous.copy_(sample)
        self.slot = (self.slot + 1) % self.window
        self.age.add_(1).clamp_max_(self.window)
        balance = (self.total[:, :2].amin(dim=1) * (2. / (self.window * self.balance_target))).clamp_(0., 1.)
        progress = (self.total[:, 2] / (self.window * self.progress_target)).clamp_(0., 1.)
        self.score.copy_(balance * progress * valid)
        return self.score
