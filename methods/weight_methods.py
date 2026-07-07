"""Multi-task learning loss-weighting / gradient-balancing methods.

This module gathers a curated set of MTL weighting methods behind a single
``WeightMethods`` facade and a ``METHODS`` registry. Select a method by its
string key (see ``METHODS`` at the bottom of the file).
"""
import copy
import random
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Union
from collections import deque

import cvxpy as cp
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize, least_squares
from kmeans_pytorch import kmeans

from methods.min_norm_solvers import MinNormSolver, gradient_normalizers

EPS = 1e-8  # for numerical stability


class WeightMethod:
    def __init__(self, n_tasks: int, device: torch.device, max_norm = 1.0):
        super().__init__()
        self.n_tasks = n_tasks
        self.device = device
        self.max_norm = max_norm

    @abstractmethod
    def get_weighted_loss(
        self,
        losses: torch.Tensor,
        shared_parameters: Union[List[torch.nn.parameter.Parameter], torch.Tensor],
        task_specific_parameters: Union[
            List[torch.nn.parameter.Parameter], torch.Tensor
        ],
        last_shared_parameters: Union[List[torch.nn.parameter.Parameter], torch.Tensor],
        representation: Union[torch.nn.parameter.Parameter, torch.Tensor],
        **kwargs,
    ):
        pass

    def backward(
        self,
        losses: torch.Tensor,
        shared_parameters: Union[
            List[torch.nn.parameter.Parameter], torch.Tensor
        ] = None,
        task_specific_parameters: Union[
            List[torch.nn.parameter.Parameter], torch.Tensor
        ] = None,
        last_shared_parameters: Union[
            List[torch.nn.parameter.Parameter], torch.Tensor
        ] = None,
        representation: Union[List[torch.nn.parameter.Parameter], torch.Tensor] = None,
        **kwargs,
    ) -> Tuple[Union[torch.Tensor, None], Union[dict, None]]:
        """

        Parameters
        ----------
        losses :
        shared_parameters :
        task_specific_parameters :
        last_shared_parameters : parameters of last shared layer/block
        representation : shared representation
        kwargs :

        Returns
        -------
        Loss, extra outputs
        """
        loss, extra_outputs = self.get_weighted_loss(
            losses=losses,
            shared_parameters=shared_parameters,
            task_specific_parameters=task_specific_parameters,
            last_shared_parameters=last_shared_parameters,
            representation=representation,
            **kwargs,
        )

        if self.max_norm > 0:
            torch.nn.utils.clip_grad_norm_(shared_parameters, self.max_norm)

        loss.backward()
        return loss, extra_outputs

    def __call__(
        self,
        losses: torch.Tensor,
        shared_parameters: Union[
            List[torch.nn.parameter.Parameter], torch.Tensor
        ] = None,
        task_specific_parameters: Union[
            List[torch.nn.parameter.Parameter], torch.Tensor
        ] = None,
        **kwargs,
    ):
        return self.backward(
            losses=losses,
            shared_parameters=shared_parameters,
            task_specific_parameters=task_specific_parameters,
            **kwargs,
        )

    def parameters(self) -> List[torch.Tensor]:
        """return learnable parameters"""
        return []


class STL(WeightMethod):
    """Single task learning"""

    def __init__(self, n_tasks, device: torch.device, main_task):
        super().__init__(n_tasks, device=device)
        self.main_task = main_task
        self.weights = torch.zeros(n_tasks, device=device)
        self.weights[main_task] = 1.0

    def get_weighted_loss(self, losses: torch.Tensor, **kwargs):
        assert len(losses) == self.n_tasks
        loss = losses[self.main_task]

        return loss, dict(weights=self.weights)


class LinearScalarization(WeightMethod):
    """Linear scalarization baseline L = sum_j w_j * l_j where l_j is the loss for task j and w_h"""

    def __init__(
        self,
        n_tasks: int,
        device: torch.device,
        task_weights: Union[List[float], torch.Tensor] = None,
    ):
        super().__init__(n_tasks, device=device)
        if task_weights is None:
            task_weights = torch.ones((n_tasks,))
        if not isinstance(task_weights, torch.Tensor):
            task_weights = torch.tensor(task_weights)
        assert len(task_weights) == n_tasks
        self.task_weights = task_weights.to(device)

    def get_weighted_loss(self, losses, **kwargs):
        loss = torch.sum(losses * self.task_weights)
        return loss, dict(weights=self.task_weights)


class ECO_LS(WeightMethod):
    """
    Linear Scalarization with Correlation Coefficient (ECO_LS)
    在LS方法基础上添加了任务相关系数惩罚项，参考CorrFAMO实现
    
    Formula:
        rho_i = Cov(l_i, L_ls) / (Std(l_i) * Std(L_ls))
        L_total = L_ls - lambda * sum(rho_i)
    """
    def __init__(
        self,
        n_tasks: int,
        device: torch.device,
        task_weights: Union[List[float], torch.Tensor] = None,
        lambda_: float = 0.1,
        history_size: int = 10,
        eps: float = 1e-8,
        max_norm: float = 1.0,
    ):
        super().__init__(n_tasks, device=device)
        if task_weights is None:
            task_weights = torch.ones((n_tasks,))
        if not isinstance(task_weights, torch.Tensor):
            task_weights = torch.tensor(task_weights)
        assert len(task_weights) == n_tasks
        self.task_weights = task_weights.to(device)
        
        # ECO_FAMO Parameters
        self.lambda_ = lambda_
        self.eps = eps
        self.max_norm = max_norm
        
        # History buffers
        self.loss_hist = deque(maxlen=history_size)
        self.weighted_loss_hist = deque(maxlen=history_size)

    def _calc_rho(self, current_losses, current_weighted_loss):
        """
        计算相关系数 rho_i = Cov(l_i, L) / (Std(l_i) * Std(L))
        参考CorrFAMO的实现
        """
        if len(self.loss_hist) < 2:
            return torch.zeros(self.n_tasks, device=current_losses.device)

        h_losses = torch.stack(list(self.loss_hist), dim=0)
        h_L = torch.stack(list(self.weighted_loss_hist), dim=0)

        all_losses = torch.cat([h_losses, current_losses.unsqueeze(0)], dim=0)
        all_L = torch.cat([h_L, current_weighted_loss.unsqueeze(0)], dim=0)

        mean_losses = all_losses.mean(dim=0, keepdim=True)
        mean_L = all_L.mean(dim=0, keepdim=True)

        delta_li = all_losses - mean_losses
        delta_L = all_L - mean_L

        var_L = (delta_L ** 2).mean(dim=0)
        var_li = (delta_li ** 2).mean(dim=0)
        cov = (delta_li * delta_L.unsqueeze(1)).mean(dim=0)

        denominator = torch.sqrt(var_li * var_L) + self.eps
        rho = cov / denominator

        return rho

    def get_weighted_loss(self, losses, **kwargs):
        ls_loss = torch.sum(losses * self.task_weights)
        
        rho = self._calc_rho(losses, ls_loss)
        corr_term = rho.sum()
        
        total_loss = ls_loss - self.lambda_ * corr_term

        self.loss_hist.append(losses.detach())
        self.weighted_loss_hist.append(ls_loss.detach())

        return total_loss, dict(
            weights=self.task_weights,
            rho=rho.detach(),
            corr_term=corr_term.detach()
        )


class Uncertainty(WeightMethod):
    """Implementation of `Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics`
    Source: https://github.com/yaringal/multi-task-learning-example/blob/master/multi-task-learning-example-pytorch.ipynb
    """

    def __init__(self, n_tasks, device: torch.device):
        super().__init__(n_tasks, device=device)
        self.logsigma = torch.tensor([0.0] * n_tasks, device=device, requires_grad=True)

    def get_weighted_loss(self, losses: torch.Tensor, **kwargs):
        loss = sum(
            [
                0.5 * (torch.exp(-logs) * loss + logs)
                for loss, logs in zip(losses, self.logsigma)
            ]
        )

        return loss, dict(
            weights=torch.exp(-self.logsigma)
        )  # NOTE: not exactly task weights

    def parameters(self) -> List[torch.Tensor]:
        return [self.logsigma]


class ECO_UW(WeightMethod):
    """
    Uncertainty Weighting with Correlation Coefficient (ECO_UW)
    在UW方法基础上添加了任务相关系数惩罚项，参考CorrFAMO实现
    
    Formula:
        rho_i = Cov(l_i, L_uw) / (Std(l_i) * Std(L_uw))
        L_total = L_uw - lambda * sum(rho_i)
    """
    def __init__(
        self,
        n_tasks: int,
        device: torch.device,
        lambda_: float = 0.1,
        history_size: int = 10,
        eps: float = 1e-8,
        max_norm: float = 1.0,
    ):
        super().__init__(n_tasks, device=device)
        # UW Base Parameters
        self.logsigma = torch.tensor([0.0] * n_tasks, device=device, requires_grad=True)
        
        # ECO_FAMO Parameters
        self.lambda_ = lambda_
        self.eps = eps
        self.max_norm = max_norm
        
        # History buffers
        self.loss_hist = deque(maxlen=history_size)
        self.weighted_loss_hist = deque(maxlen=history_size)

    def _calc_rho(self, current_losses, current_weighted_loss):
        """
        计算相关系数 rho_i = Cov(l_i, L) / (Std(l_i) * Std(L))
        参考CorrFAMO的实现
        """
        # 处理历史数据不足的情况
        if len(self.loss_hist) < 2:
            return torch.zeros(self.n_tasks, device=current_losses.device)

        # 准备数据：历史数据 + 当前数据
        h_losses = torch.stack(list(self.loss_hist), dim=0)
        h_L = torch.stack(list(self.weighted_loss_hist), dim=0)

        # 拼接当前步骤
        all_losses = torch.cat([h_losses, current_losses.unsqueeze(0)], dim=0)
        all_L = torch.cat([h_L, current_weighted_loss.unsqueeze(0)], dim=0)

        # 计算偏差（Delta）
        mean_losses = all_losses.mean(dim=0, keepdim=True)
        mean_L = all_L.mean(dim=0, keepdim=True)

        delta_li = all_losses - mean_losses
        delta_L = all_L - mean_L

        # 计算方差和协方差
        var_L = (delta_L ** 2).mean(dim=0)
        var_li = (delta_li ** 2).mean(dim=0)
        cov = (delta_li * delta_L.unsqueeze(1)).mean(dim=0)

        # 计算相关系数
        denominator = torch.sqrt(var_li * var_L) + self.eps
        rho = cov / denominator

        return rho

    def get_weighted_loss(self, losses: torch.Tensor, **kwargs):
        # UW Phase
        uw_loss = sum(
            [
                0.5 * (torch.exp(-logs) * loss + logs)
                for loss, logs in zip(losses, self.logsigma)
            ]
        )

        # ECO_FAMO Phase
        rho = self._calc_rho(losses, uw_loss)
        corr_term = rho.sum()
        
        # 应用相关系数惩罚
        total_loss = uw_loss - self.lambda_ * corr_term

        # 更新历史
        self.loss_hist.append(losses.detach())
        self.weighted_loss_hist.append(uw_loss.detach())

        return total_loss, dict(
            weights=torch.exp(-self.logsigma),
            rho=rho.detach(),
            corr_term=corr_term.detach()
        )

    def parameters(self) -> List[torch.Tensor]:
        return [self.logsigma]


class ScaleInvariantLinearScalarization(WeightMethod):
    """Linear scalarization baseline L = sum_j w_j * l_j where l_j is the loss for task j and w_h"""

    def __init__(
        self,
        n_tasks: int,
        device: torch.device,
        task_weights: Union[List[float], torch.Tensor] = None,
    ):
        super().__init__(n_tasks, device=device)
        if task_weights is None:
            task_weights = torch.ones((n_tasks,))
        if not isinstance(task_weights, torch.Tensor):
            task_weights = torch.tensor(task_weights)
        assert len(task_weights) == n_tasks
        self.task_weights = task_weights.to(device)

    def get_weighted_loss(self, losses, **kwargs):
        loss = torch.sum(torch.log(losses) * self.task_weights)
        return loss, dict(weights=self.task_weights)


class RLW(WeightMethod):
    """Random loss weighting: https://arxiv.org/pdf/2111.10603.pdf"""

    def __init__(self, n_tasks, device: torch.device):
        super().__init__(n_tasks, device=device)

    def get_weighted_loss(self, losses: torch.Tensor, **kwargs):
        assert len(losses) == self.n_tasks
        weight = (F.softmax(torch.randn(self.n_tasks), dim=-1)).to(self.device)
        loss = torch.sum(losses * weight)

        return loss, dict(weights=weight)


class DynamicWeightAverage(WeightMethod):
    """Dynamic Weight Average from `End-to-End Multi-Task Learning with Attention`.
    Modification of: https://github.com/lorenmt/mtan/blob/master/im2im_pred/model_segnet_split.py#L242
    """

    def __init__(
        self, n_tasks, device: torch.device, iteration_window: int = 25, temp=2.0
    ):
        """

        Parameters
        ----------
        n_tasks :
        iteration_window : 'iteration' loss is averaged over the last 'iteration_window' losses
        temp :
        """
        super().__init__(n_tasks, device=device)
        self.iteration_window = iteration_window
        self.temp = temp
        self.running_iterations = 0
        self.costs = np.ones((iteration_window * 2, n_tasks), dtype=np.float32)
        self.weights = np.ones(n_tasks, dtype=np.float32)

    def get_weighted_loss(self, losses, **kwargs):

        cost = losses.detach().cpu().numpy()

        # update costs - fifo
        self.costs[:-1, :] = self.costs[1:, :]
        self.costs[-1, :] = cost

        if self.running_iterations > self.iteration_window:
            ws = self.costs[self.iteration_window :, :].mean(0) / self.costs[
                : self.iteration_window, :
            ].mean(0)
            self.weights = (self.n_tasks * np.exp(ws / self.temp)) / (
                np.exp(ws / self.temp)
            ).sum()

        task_weights = torch.from_numpy(self.weights.astype(np.float32)).to(
            losses.device
        )
        loss = (task_weights * losses).mean()

        self.running_iterations += 1

        return loss, dict(weights=task_weights)


class PCGrad(WeightMethod):
    """Modification of: https://github.com/WeiChengTseng/Pytorch-PCGrad/blob/master/pcgrad.py

    @misc{Pytorch-PCGrad,
      author = {Wei-Cheng Tseng},
      title = {WeiChengTseng/Pytorch-PCGrad},
      url = {https://github.com/WeiChengTseng/Pytorch-PCGrad.git},
      year = {2020}
    }

    """

    def __init__(self, n_tasks: int, device: torch.device, reduction="sum"):
        super().__init__(n_tasks, device=device)
        assert reduction in ["mean", "sum"]
        self.reduction = reduction

    def get_weighted_loss(
        self,
        losses: torch.Tensor,
        shared_parameters: Union[
            List[torch.nn.parameter.Parameter], torch.Tensor
        ] = None,
        task_specific_parameters: Union[
            List[torch.nn.parameter.Parameter], torch.Tensor
        ] = None,
        **kwargs,
    ):
        raise NotImplementedError

    def _set_pc_grads(self, losses, shared_parameters, task_specific_parameters=None):
        # shared part
        shared_grads = []
        for l in losses:
            shared_grads.append(
                torch.autograd.grad(l, shared_parameters, retain_graph=True)
            )

        if isinstance(shared_parameters, torch.Tensor):
            shared_parameters = [shared_parameters]
        non_conflict_shared_grads = self._project_conflicting(shared_grads)
        for p, g in zip(shared_parameters, non_conflict_shared_grads):
            p.grad = g

        # task specific part
        if task_specific_parameters is not None:
            task_specific_grads = torch.autograd.grad(
                losses.sum(), task_specific_parameters
            )
            if isinstance(task_specific_parameters, torch.Tensor):
                task_specific_parameters = [task_specific_parameters]
            for p, g in zip(task_specific_parameters, task_specific_grads):
                p.grad = g

    def _project_conflicting(self, grads: List[Tuple[torch.Tensor]]):
        pc_grad = copy.deepcopy(grads)
        for g_i in pc_grad:
            random.shuffle(grads)
            for g_j in grads:
                g_i_g_j = sum(
                    [
                        torch.dot(torch.flatten(grad_i), torch.flatten(grad_j))
                        for grad_i, grad_j in zip(g_i, g_j)
                    ]
                )
                if g_i_g_j < 0:
                    g_j_norm_square = (
                        torch.norm(torch.cat([torch.flatten(g) for g in g_j])) ** 2
                    )
                    for grad_i, grad_j in zip(g_i, g_j):
                        grad_i -= g_i_g_j * grad_j / g_j_norm_square

        merged_grad = [sum(g) for g in zip(*pc_grad)]
        if self.reduction == "mean":
            merged_grad = [g / self.n_tasks for g in merged_grad]

        return merged_grad

    def backward(
        self,
        losses: torch.Tensor,
        parameters: Union[List[torch.nn.parameter.Parameter], torch.Tensor] = None,
        shared_parameters: Union[
            List[torch.nn.parameter.Parameter], torch.Tensor
        ] = None,
        task_specific_parameters: Union[
            List[torch.nn.parameter.Parameter], torch.Tensor
        ] = None,
        **kwargs,
    ):
        self._set_pc_grads(losses, shared_parameters, task_specific_parameters)
        # make sure the solution for shared params has norm <= self.eps
        if self.max_norm > 0:
            torch.nn.utils.clip_grad_norm_(shared_parameters, self.max_norm)
        return None, {}  # NOTE: to align with all other weight methods


class MGDA(WeightMethod):
    """Based on the official implementation of: Multi-Task Learning as Multi-Objective Optimization
    Ozan Sener, Vladlen Koltun
    Neural Information Processing Systems (NeurIPS) 2018
    https://github.com/intel-isl/MultiObjectiveOptimization

    """

    def __init__(
        self, n_tasks, device: torch.device, params="shared", normalization="none"
    ):
        super().__init__(n_tasks, device=device)
        self.solver = MinNormSolver()
        assert params in ["shared", "last", "rep"]
        self.params = params
        assert normalization in ["norm", "loss", "loss+", "none"]
        self.normalization = normalization

    @staticmethod
    def _flattening(grad):
        return torch.cat(
            tuple(
                g.reshape(
                    -1,
                )
                for i, g in enumerate(grad)
            ),
            dim=0,
        )

    def get_weighted_loss(
        self,
        losses,
        shared_parameters=None,
        last_shared_parameters=None,
        representation=None,
        **kwargs,
    ):
        """

        Parameters
        ----------
        losses :
        shared_parameters :
        last_shared_parameters :
        representation :
        kwargs :

        Returns
        -------

        """
        # Our code
        grads = {}
        params = dict(
            rep=representation, shared=shared_parameters, last=last_shared_parameters
        )[self.params]
        for i, loss in enumerate(losses):
            g = list(
                torch.autograd.grad(
                    loss,
                    params,
                    retain_graph=True,
                )
            )
            # Normalize all gradients, this is optional and not included in the paper.

            grads[i] = [torch.flatten(grad) for grad in g]

        gn = gradient_normalizers(grads, losses, self.normalization)
        for t in range(self.n_tasks):
            for gr_i in range(len(grads[t])):
                grads[t][gr_i] = grads[t][gr_i] / gn[t]

        sol, min_norm = self.solver.find_min_norm_element(
            [grads[t] for t in range(len(grads))]
        )
        sol = sol * self.n_tasks  # make sure it sums to self.n_tasks
        weighted_loss = sum([losses[i] * sol[i] for i in range(len(sol))])

        return weighted_loss, dict(weights=torch.from_numpy(sol.astype(np.float32)))


class LOG_MGDA(WeightMethod):
    """Based on the official implementation of: Multi-Task Learning as Multi-Objective Optimization
    Ozan Sener, Vladlen Koltun
    Neural Information Processing Systems (NeurIPS) 2018
    https://github.com/intel-isl/MultiObjectiveOptimization

    """

    def __init__(
        self, n_tasks, device: torch.device, params="shared", normalization="none",
        max_norm=1.0,
    ):
        super().__init__(n_tasks, device=device)
        self.solver = MinNormSolver()
        assert params in ["shared", "last", "rep"]
        self.params = params
        assert normalization in ["norm", "loss", "loss+", "none"]
        self.normalization = normalization
        self.max_norm = max_norm

    @staticmethod
    def _flattening(grad):
        return torch.cat(
            tuple(
                g.reshape(
                    -1,
                )
                for i, g in enumerate(grad)
            ),
            dim=0,
        )

    def get_weighted_loss(
        self,
        losses,
        shared_parameters=None,
        last_shared_parameters=None,
        representation=None,
        **kwargs,
    ):
        """

        Parameters
        ----------
        losses :
        shared_parameters :
        last_shared_parameters :
        representation :
        kwargs :

        Returns
        -------

        """
        # Our code
        grads = {}
        params = dict(
            rep=representation, shared=shared_parameters, last=last_shared_parameters
        )[self.params]
        for i, loss in enumerate(losses):
            g = list(
                torch.autograd.grad(
                    (loss + 1e-8).log(),
                    params,
                    retain_graph=True,
                )
            )
            # Normalize all gradients, this is optional and not included in the paper.

            grads[i] = [torch.flatten(grad) for grad in g]

        gn = gradient_normalizers(grads, losses, self.normalization)
        for t in range(self.n_tasks):
            for gr_i in range(len(grads[t])):
                grads[t][gr_i] = grads[t][gr_i] / gn[t]

        sol, min_norm = self.solver.find_min_norm_element(
            [grads[t] for t in range(len(grads))]
        )
        #sol = sol * self.n_tasks  # make sure it sums to self.n_tasks
        c = sum([ sol[i] / (losses[i] + 1e-8).detach() for i in range(len(sol))])
        weighted_loss = sum([(losses[i] + 1e-8).log() * sol[i] / c for i in range(len(sol))])
        return weighted_loss, dict(weights=torch.from_numpy(sol.astype(np.float32)))


class GradDrop(WeightMethod):
    def __init__(self, n_tasks, device: torch.device, max_norm=1.0):
        super().__init__(n_tasks, device=device)
        self.max_norm = max_norm

    def get_weighted_loss(
        self,
        losses,
        shared_parameters,
        **kwargs,
    ):
        """
        Parameters
        ----------
        losses :
        shared_parameters : shared parameters
        kwargs :
        Returns
        -------
        """
        # NOTE: we allow only shared params for now. Need to see paper for other options.
        grad_dims = []
        for param in shared_parameters:
            grad_dims.append(param.data.numel())
        grads = torch.Tensor(sum(grad_dims), self.n_tasks).to(self.device)

        for i in range(self.n_tasks):
            if i < self.n_tasks:
                losses[i].backward(retain_graph=True)
            else:
                losses[i].backward()
            self.grad2vec(shared_parameters, grads, grad_dims, i)
            # multi_task_model.zero_grad_shared_modules()
            for p in shared_parameters:
                p.grad = None

        P = 0.5 * (1. + grads.sum(1) / (grads.abs().sum(1)+1e-8))
        U = torch.rand_like(grads[:,0])
        M = P.gt(U).view(-1,1)*grads.gt(0) + P.lt(U).view(-1,1)*grads.lt(0)
        g = (grads * M.float()).mean(1)
        self.overwrite_grad(shared_parameters, g, grad_dims)

    @staticmethod
    def grad2vec(shared_params, grads, grad_dims, task):
        # store the gradients
        grads[:, task].fill_(0.0)
        cnt = 0
        # for mm in m.shared_modules():
        #     for p in mm.parameters():

        for param in shared_params:
            grad = param.grad
            if grad is not None:
                grad_cur = grad.data.detach().clone()
                beg = 0 if cnt == 0 else sum(grad_dims[:cnt])
                en = sum(grad_dims[: cnt + 1])
                grads[beg:en, task].copy_(grad_cur.data.view(-1))
            cnt += 1

    def overwrite_grad(self, shared_parameters, newgrad, grad_dims):
        newgrad = newgrad * self.n_tasks  # to match the sum loss
        cnt = 0

        # for mm in m.shared_modules():
        #     for param in mm.parameters():
        for param in shared_parameters:
            beg = 0 if cnt == 0 else sum(grad_dims[:cnt])
            en = sum(grad_dims[: cnt + 1])
            this_grad = newgrad[beg:en].contiguous().view(param.data.size())
            param.grad = this_grad.data.clone()
            cnt += 1

    def backward(
        self,
        losses: torch.Tensor,
        parameters: Union[List[torch.nn.parameter.Parameter], torch.Tensor] = None,
        shared_parameters: Union[
            List[torch.nn.parameter.Parameter], torch.Tensor
        ] = None,
        task_specific_parameters: Union[
            List[torch.nn.parameter.Parameter], torch.Tensor
        ] = None,
        **kwargs,
    ):
        #GTG, w = self.get_weighted_loss(losses, shared_parameters)
        self.get_weighted_loss(losses, shared_parameters)
        if self.max_norm > 0:
            torch.nn.utils.clip_grad_norm_(shared_parameters, self.max_norm)
        return None, None  # NOTE: to align with all other weight methods


class CAGrad(WeightMethod):
    def __init__(self, n_tasks, device: torch.device, c=0.4, max_norm=1.0):
        super().__init__(n_tasks, device=device)
        self.c = c
        self.max_norm = max_norm

    def get_weighted_loss(
        self,
        losses,
        shared_parameters,
        **kwargs,
    ):
        """
        Parameters
        ----------
        losses :
        shared_parameters : shared parameters
        kwargs :
        Returns
        -------
        """
        # NOTE: we allow only shared params for now. Need to see paper for other options.
        grad_dims = []
        for param in shared_parameters:
            grad_dims.append(param.data.numel())
        grads = torch.Tensor(sum(grad_dims), self.n_tasks).to(self.device)

        for i in range(self.n_tasks):
            if i < self.n_tasks:
                losses[i].backward(retain_graph=True)
            else:
                losses[i].backward()
            self.grad2vec(shared_parameters, grads, grad_dims, i)
            # multi_task_model.zero_grad_shared_modules()
            for p in shared_parameters:
                p.grad = None

        g, GTG, w_cpu = self.cagrad(grads, alpha=self.c, rescale=1)
        self.overwrite_grad(shared_parameters, g, grad_dims)
        return GTG, w_cpu

    def cagrad(self, grads, alpha=0.5, rescale=1):
        GG = grads.t().mm(grads).cpu()  # [num_tasks, num_tasks]
        g0_norm = (GG.mean() + 1e-8).sqrt()  # norm of the average gradient

        x_start = np.ones(self.n_tasks) / self.n_tasks
        bnds = tuple((0, 1) for x in x_start)
        cons = {"type": "eq", "fun": lambda x: 1 - sum(x)}
        A = GG.numpy()
        b = x_start.copy()
        c = (alpha * g0_norm + 1e-8).item()

        def objfn(x):
            return (
                x.reshape(1, self.n_tasks).dot(A).dot(b.reshape(self.n_tasks, 1))
                + c
                * np.sqrt(
                    x.reshape(1, self.n_tasks).dot(A).dot(x.reshape(self.n_tasks, 1))
                    + 1e-8
                )
            ).sum()

        res = minimize(objfn, x_start, bounds=bnds, constraints=cons)
        w_cpu = res.x
        ww = torch.Tensor(w_cpu).to(grads.device)
        gw = (grads * ww.view(1, -1)).sum(1)
        gw_norm = gw.norm()
        lmbda = c / (gw_norm + 1e-8)
        g = grads.mean(1) + lmbda * gw
        if rescale == 0:
            return g, GG.numpy(), w_cpu
        elif rescale == 1:
            return g / (1 + alpha ** 2), GG.numpy(), w_cpu
        else:
            return g / (1 + alpha), GG.numpy(), w_cpu

    @staticmethod
    def grad2vec(shared_params, grads, grad_dims, task):
        # store the gradients
        grads[:, task].fill_(0.0)
        cnt = 0
        # for mm in m.shared_modules():
        #     for p in mm.parameters():

        for param in shared_params:
            grad = param.grad
            if grad is not None:
                grad_cur = grad.data.detach().clone()
                beg = 0 if cnt == 0 else sum(grad_dims[:cnt])
                en = sum(grad_dims[: cnt + 1])
                grads[beg:en, task].copy_(grad_cur.data.view(-1))
            cnt += 1

    def overwrite_grad(self, shared_parameters, newgrad, grad_dims):
        newgrad = newgrad * self.n_tasks  # to match the sum loss
        cnt = 0

        # for mm in m.shared_modules():
        #     for param in mm.parameters():
        for param in shared_parameters:
            beg = 0 if cnt == 0 else sum(grad_dims[:cnt])
            en = sum(grad_dims[: cnt + 1])
            this_grad = newgrad[beg:en].contiguous().view(param.data.size())
            param.grad = this_grad.data.clone()
            cnt += 1

    def backward(
        self,
        losses: torch.Tensor,
        parameters: Union[List[torch.nn.parameter.Parameter], torch.Tensor] = None,
        shared_parameters: Union[
            List[torch.nn.parameter.Parameter], torch.Tensor
        ] = None,
        task_specific_parameters: Union[
            List[torch.nn.parameter.Parameter], torch.Tensor
        ] = None,
        **kwargs,
    ):
        GTG, w = self.get_weighted_loss(losses, shared_parameters)
        if self.max_norm > 0:
            torch.nn.utils.clip_grad_norm_(shared_parameters, self.max_norm)
        return None, {"GTG": GTG, "weights": w}  # NOTE: to align with all other weight methods


class LOG_CAGrad(WeightMethod):
    def __init__(self, n_tasks, device: torch.device, c=0.4, max_norm=1.0):
        super().__init__(n_tasks, device=device)
        self.max_norm = max_norm
        self.c = c

    def get_weighted_loss(
        self,
        losses,
        shared_parameters,
        **kwargs,
    ):
        """
        Parameters
        ----------
        losses :
        shared_parameters : shared parameters
        kwargs :
        Returns
        -------
        """
        # NOTE: we allow only shared params for now. Need to see paper for other options.
        grad_dims = []
        for param in shared_parameters:
            grad_dims.append(param.data.numel())
        grads = torch.Tensor(sum(grad_dims), self.n_tasks).to(self.device)

        for i in range(self.n_tasks):
            if i < self.n_tasks:
                (losses[i].log()).backward(retain_graph=True)
            else:
                (losses[i].log()).backward()
            self.grad2vec(shared_parameters, grads, grad_dims, i)
            # multi_task_model.zero_grad_shared_modules()
            for p in shared_parameters:
                p.grad = None

        g, GTG, w_cpu = self.cagrad(grads, alpha=self.c, rescale=1)
        self.overwrite_grad(shared_parameters, g, grad_dims)
        #if self.max_norm > 0:
        #    torch.nn.utils.clip_grad_norm_(shared_parameters+task_specific_parameters, self.max_norm)
        return GTG, w_cpu

    def cagrad(self, grads, alpha=0.5, rescale=1):
        GG = grads.t().mm(grads).cpu()  # [num_tasks, num_tasks]
        g0_norm = (GG.mean() + 1e-8).sqrt()  # norm of the average gradient

        x_start = np.ones(self.n_tasks) / self.n_tasks
        bnds = tuple((0, 1) for x in x_start)
        cons = {"type": "eq", "fun": lambda x: 1 - sum(x)}
        A = GG.numpy()
        b = x_start.copy()
        c = (alpha * g0_norm + 1e-8).item()

        def objfn(x):
            return (
                x.reshape(1, self.n_tasks).dot(A).dot(b.reshape(self.n_tasks, 1))
                + c
                * np.sqrt(
                    x.reshape(1, self.n_tasks).dot(A).dot(x.reshape(self.n_tasks, 1))
                    + 1e-8
                )
            ).sum()

        res = minimize(objfn, x_start, bounds=bnds, constraints=cons)
        w_cpu = res.x
        ww = torch.Tensor(w_cpu).to(grads.device)
        gw = (grads * ww.view(1, -1)).sum(1)
        gw_norm = gw.norm()
        lmbda = c / (gw_norm + 1e-8)
        g = grads.mean(1) + lmbda * gw
        if rescale == 0:
            return g, GG.numpy(), w_cpu
        elif rescale == 1:
            return g / (1 + alpha ** 2), GG.numpy(), w_cpu
        else:
            return g / (1 + alpha), GG.numpy(), w_cpu

    @staticmethod
    def grad2vec(shared_params, grads, grad_dims, task):
        # store the gradients
        grads[:, task].fill_(0.0)
        cnt = 0
        # for mm in m.shared_modules():
        #     for p in mm.parameters():

        for param in shared_params:
            grad = param.grad
            if grad is not None:
                grad_cur = grad.data.detach().clone()
                beg = 0 if cnt == 0 else sum(grad_dims[:cnt])
                en = sum(grad_dims[: cnt + 1])
                grads[beg:en, task].copy_(grad_cur.data.view(-1))
            cnt += 1

    def overwrite_grad(self, shared_parameters, newgrad, grad_dims):
        newgrad = newgrad * self.n_tasks  # to match the sum loss
        cnt = 0

        # for mm in m.shared_modules():
        #     for param in mm.parameters():
        for param in shared_parameters:
            beg = 0 if cnt == 0 else sum(grad_dims[:cnt])
            en = sum(grad_dims[: cnt + 1])
            this_grad = newgrad[beg:en].contiguous().view(param.data.size())
            param.grad = this_grad.data.clone()
            cnt += 1

    def backward(
        self,
        losses: torch.Tensor,
        parameters: Union[List[torch.nn.parameter.Parameter], torch.Tensor] = None,
        shared_parameters: Union[
            List[torch.nn.parameter.Parameter], torch.Tensor
        ] = None,
        task_specific_parameters: Union[
            List[torch.nn.parameter.Parameter], torch.Tensor
        ] = None,
        **kwargs,
    ):
        GTG, w = self.get_weighted_loss(losses, shared_parameters)
        if self.max_norm > 0:
            torch.nn.utils.clip_grad_norm_(shared_parameters, self.max_norm)
        return None, {"GTG": GTG, "weights": w}  # NOTE: to align with all other weight methods


class IMTLG(WeightMethod):
    """TOWARDS IMPARTIAL MULTI-TASK LEARNING: https://openreview.net/pdf?id=IMPnRXEWpvr"""

    def __init__(self, n_tasks, device: torch.device):
        super().__init__(n_tasks, device=device)

    def get_weighted_loss(
        self,
        losses,
        shared_parameters,
        **kwargs,
    ):
        grads = {}
        norm_grads = {}

        for i, loss in enumerate(losses):
            g = list(
                torch.autograd.grad(
                    loss,
                    shared_parameters,
                    retain_graph=True,
                )
            )
            grad = torch.cat([torch.flatten(grad) for grad in g])
            norm_term = torch.norm(grad)

            grads[i] = grad
            norm_grads[i] = grad / norm_term

        G = torch.stack(tuple(v for v in grads.values()))
        GTG = torch.mm(G, G.t())

        D = (
            G[
                0,
            ]
            - G[
                1:,
            ]
        )

        U = torch.stack(tuple(v for v in norm_grads.values()))
        U = (
            U[
                0,
            ]
            - U[
                1:,
            ]
        )
        first_element = torch.matmul(
            G[
                0,
            ],
            U.t(),
        )
        try:
            second_element = torch.inverse(torch.matmul(D, U.t()))
        except:
            # workaround for cases where matrix is singular
            second_element = torch.inverse(
                torch.eye(self.n_tasks - 1, device=self.device) * 1e-8
                + torch.matmul(D, U.t())
            )

        alpha_ = torch.matmul(first_element, second_element)
        alpha = torch.cat(
            (torch.tensor(1 - alpha_.sum(), device=self.device).unsqueeze(-1), alpha_)
        )

        loss = torch.sum(losses * alpha)
        extra_outputs = {}
        extra_outputs["weights"] = alpha
        extra_outputs["GTG"] = GTG.detach().cpu().numpy()
        return loss, extra_outputs


class LOG_IMTLG(WeightMethod):
    """TOWARDS IMPARTIAL MULTI-TASK LEARNING: https://openreview.net/pdf?id=IMPnRXEWpvr"""

    def __init__(self, n_tasks, device: torch.device):
        super().__init__(n_tasks, device=device)

    def get_weighted_loss(
        self,
        losses,
        shared_parameters,
        **kwargs,
    ):
        grads = {}
        norm_grads = {}

        for i, loss in enumerate(losses):
            g = list(
                torch.autograd.grad(
                    (loss + EPS).log(),
                    shared_parameters,
                    retain_graph=True,
                )
            )
            grad = torch.cat([torch.flatten(grad) for grad in g])
            norm_term = torch.norm(grad)

            grads[i] = grad
            norm_grads[i] = grad / norm_term

        G = torch.stack(tuple(v for v in grads.values()))
        GTG = torch.mm(G, G.t())

        D = (
            G[
                0,
            ]
            - G[
                1:,
            ]
        )

        U = torch.stack(tuple(v for v in norm_grads.values()))
        U = (
            U[
                0,
            ]
            - U[
                1:,
            ]
        )
        first_element = torch.matmul(
            G[
                0,
            ],
            U.t(),
        )
        try:
            second_element = torch.inverse(torch.matmul(D, U.t()))
        except:
            # workaround for cases where matrix is singular
            second_element = torch.inverse(
                torch.eye(self.n_tasks - 1, device=self.device) * 1e-8
                + torch.matmul(D, U.t())
            )

        alpha_ = torch.matmul(first_element, second_element)
        alpha = torch.cat(
            (torch.tensor(1 - alpha_.sum(), device=self.device).unsqueeze(-1), alpha_)
        )

        loss = torch.sum((losses + EPS).log() * alpha)
        extra_outputs = {}
        extra_outputs["weights"] = alpha
        extra_outputs["GTG"] = GTG.detach().cpu().numpy()
        return loss, extra_outputs


class NashMTL(WeightMethod):
    def __init__(
        self,
        n_tasks: int,
        device: torch.device,
        max_norm: float = 1.0,
        update_weights_every: int = 1,
        optim_niter=20,
    ):
        super(NashMTL, self).__init__(
            n_tasks=n_tasks,
            device=device,
        )

        self.optim_niter = optim_niter
        self.update_weights_every = update_weights_every
        self.max_norm = max_norm

        self.prvs_alpha_param = None
        self.normalization_factor = np.ones((1,))
        self.init_gtg = self.init_gtg = np.eye(self.n_tasks)
        self.step = 0.0
        self.prvs_alpha = np.ones(self.n_tasks, dtype=np.float32)

    def _stop_criteria(self, gtg, alpha_t):
        return (
            (self.alpha_param.value is None)
            or (np.linalg.norm(gtg @ alpha_t - 1 / (alpha_t + 1e-10)) < 1e-3)
            or (
                np.linalg.norm(self.alpha_param.value - self.prvs_alpha_param.value)
                < 1e-6
            )
        )

    def solve_optimization(self, gtg: np.array):
        self.G_param.value = gtg
        self.normalization_factor_param.value = self.normalization_factor

        alpha_t = self.prvs_alpha
        for _ in range(self.optim_niter):
            self.alpha_param.value = alpha_t
            self.prvs_alpha_param.value = alpha_t

            try:
                self.prob.solve(solver=cp.ECOS, warm_start=True, max_iters=100)
            except:
                self.alpha_param.value = self.prvs_alpha_param.value

            if self._stop_criteria(gtg, alpha_t):
                break

            alpha_t = self.alpha_param.value

        if alpha_t is not None:
            self.prvs_alpha = alpha_t

        return self.prvs_alpha

    def _calc_phi_alpha_linearization(self):
        G_prvs_alpha = self.G_param @ self.prvs_alpha_param
        prvs_phi_tag = 1 / self.prvs_alpha_param + (1 / G_prvs_alpha) @ self.G_param
        phi_alpha = prvs_phi_tag @ (self.alpha_param - self.prvs_alpha_param)
        return phi_alpha

    def _init_optim_problem(self):
        self.alpha_param = cp.Variable(shape=(self.n_tasks,), nonneg=True)
        self.prvs_alpha_param = cp.Parameter(
            shape=(self.n_tasks,), value=self.prvs_alpha
        )
        self.G_param = cp.Parameter(
            shape=(self.n_tasks, self.n_tasks), value=self.init_gtg
        )
        self.normalization_factor_param = cp.Parameter(
            shape=(1,), value=np.array([1.0])
        )

        self.phi_alpha = self._calc_phi_alpha_linearization()

        G_alpha = self.G_param @ self.alpha_param
        constraint = []
        for i in range(self.n_tasks):
            constraint.append(
                -cp.log(self.alpha_param[i] * self.normalization_factor_param)
                - cp.log(G_alpha[i])
                <= 0
            )
        obj = cp.Minimize(
            cp.sum(G_alpha) + self.phi_alpha / self.normalization_factor_param
        )
        self.prob = cp.Problem(obj, constraint)

    def get_weighted_loss(
        self,
        losses,
        shared_parameters,
        **kwargs,
    ):
        """

        Parameters
        ----------
        losses :
        shared_parameters : shared parameters
        kwargs :

        Returns
        -------

        """

        extra_outputs = dict()
        if self.step == 0:
            self._init_optim_problem()

        if (self.step % self.update_weights_every) == 0:
            self.step += 1

            grads = {}
            for i, loss in enumerate(losses):
                g = list(
                    torch.autograd.grad(
                        loss,
                        shared_parameters,
                        retain_graph=True,
                    )
                )
                grad = torch.cat([torch.flatten(grad) for grad in g])
                grads[i] = grad

            G = torch.stack(tuple(v for v in grads.values()))
            GTG = torch.mm(G, G.t())

            self.normalization_factor = (
                torch.norm(GTG).detach().cpu().numpy().reshape((1,))
            )
            GTG = GTG / self.normalization_factor.item()
            alpha = self.solve_optimization(GTG.cpu().detach().numpy())
            alpha = torch.from_numpy(alpha)

        else:
            self.step += 1
            alpha = self.prvs_alpha

        weighted_loss = sum([losses[i] * alpha[i] for i in range(len(alpha))])
        extra_outputs["weights"] = alpha
        extra_outputs["GTG"] = GTG.detach().cpu().numpy()
        return weighted_loss, extra_outputs


class FAMO(WeightMethod):
    """Linear scalarization baseline L = sum_j w_j * l_j where l_j is the loss for task j and w_h"""

    def __init__(
        self,
        n_tasks: int,
        device: torch.device,
        gamma: float = 1e-5,
        w_lr: float = 0.025,
        task_weights: Union[List[float], torch.Tensor] = None,
        max_norm: float = 1.0,
    ):
        super().__init__(n_tasks, device=device)
        self.min_losses = torch.zeros(n_tasks).to(device)
        self.w = torch.tensor([0.0] * n_tasks, device=device, requires_grad=True)
        self.w_opt = torch.optim.Adam([self.w], lr=w_lr, weight_decay=gamma)
        self.max_norm = max_norm
    
    def set_min_losses(self, losses):
        self.min_losses = losses

    def get_weighted_loss(self, losses, **kwargs):
        self.prev_loss = losses
        z = F.softmax(self.w, -1)
        D = losses - self.min_losses + 1e-8
        c = (z / D).sum().detach()
        loss = (D.log() * z / c).sum()
        return loss, {"weights": z, "logits": self.w.detach().clone()}

    def update(self, curr_loss):
        delta = (self.prev_loss - self.min_losses + 1e-8).log() - \
                (curr_loss      - self.min_losses + 1e-8).log()
        with torch.enable_grad():
            d = torch.autograd.grad(F.softmax(self.w, -1),
                                    self.w,
                                    grad_outputs=delta.detach())[0]
        self.w_opt.zero_grad()
        self.w.grad = d
        self.w_opt.step()


class ADC_FAMO(WeightMethod):
    """Optimistic PFAMO (ADC_FAMO): 融合乐观梯度下降和协方差惩罚的FAMO改进版本
    
    结合OFAMO的乐观梯度预测和PFAMO的任务冲突惩罚：
    ξ_{t+1} = ξ_t − β[(1+γ2)δ_t − γ2δ_{t-1} + γξ_t + p_t]
    其中：
    - γ2：乐观梯度强度参数
    - p_t：协方差惩罚向量，p_i,t = γ3·∑_{j≠i} min(0,C_ij,t)
    - C_ij,t：任务i和j的损失变化协方差
    - ΔL_i,t：任务i的对数损失变化
    
    优化版本主要改进：
    - 移除迭代计数，简化首次迭代处理（首次迭代等效于OFAMO的首次迭代）
    - 向量化协方差惩罚计算，移除嵌套循环
    - 简化detach操作，减少不必要的克隆
    - 优化梯度处理流程
    
    参数:
    n_tasks: 任务数量
    device: 计算设备
    gamma: 原始FAMO的衰减系数（默认1e-5）
    gamma2: 乐观梯度强度参数（默认0.1）
    gamma3: 惩罚强度超参数（默认0.1）
    w_lr: 权重学习率（默认0.025）
    cov_history_size: 协方差计算的历史缓冲区大小（默认10）
    task_weights: 初始任务权重
    max_norm: 梯度裁剪的最大范数
    """

    def __init__(
        self,
        n_tasks: int,
        device: torch.device,
        gamma: float = 1e-5,
        gamma2: float = 0.1,
        gamma3: float = 0.1,
        w_lr: float = 0.025,
        cov_history_size: int = 10,
        task_weights: Union[List[float], torch.Tensor] = None,
        max_norm: float = 1.0,
    ):
        super().__init__(n_tasks, device=device)
        self.min_losses = torch.zeros(n_tasks).to(device)
        self.w = torch.tensor([0.0] * n_tasks, device=device, requires_grad=True)
        self.w_opt = torch.optim.Adam([self.w], lr=w_lr, weight_decay=gamma)
        self.max_norm = max_norm
        
        # OPFAMO特有参数
        self.gamma2 = gamma2
        self.gamma3 = gamma3
        self.cov_history_size = cov_history_size
        
        # 使用张量存储历史数据，提高效率
        self.loss_change_history = torch.zeros(cov_history_size, n_tasks).to(device)
        self.history_index = 0
        self.history_count = 0
        
        # 存储前一次的delta值（OFAMO需要）
        self.delta_prev = torch.zeros(n_tasks).to(device)
        # 存储前一次的损失值
        self.prev_loss = None
    
    def set_min_losses(self, losses):
        self.min_losses = losses

    def get_weighted_loss(self, losses, **kwargs):
        self.prev_loss = losses.detach()
        z = F.softmax(self.w, -1)
        D = losses - self.min_losses + 1e-8
        c = (z / D).sum().detach()
        loss = (D.log() * z / c).sum()
        return loss, {"weights": z, "logits": self.w.detach().clone()}

    def update(self, curr_loss):
        delta_L = (self.prev_loss - self.min_losses+ 1e-8).log() - (curr_loss - self.min_losses+ 1e-8).log()
        
        # 更新损失变化历史
        self._update_loss_change_history(delta_L)
        
        # 计算梯度信号d
        with torch.enable_grad():
            z = F.softmax(self.w, -1)
            d = torch.autograd.grad(z, self.w, grad_outputs=delta_L.detach())[0]
        
        # 计算协方差惩罚项
        penalty = self._compute_covariance_penalty()
        
        # 构建有效的梯度更新
        self.w_opt.zero_grad()
        
        # 使用统一的更新规则，首次迭代时delta_prev为全0向量，等效于OFAMO首次迭代
        effective_grad = (1 + self.gamma2) * d - self.gamma2 * self.delta_prev + penalty
        
        self.w.grad = effective_grad
        self.w_opt.step()
        
        # 保存当前delta以供下次迭代使用
        self.delta_prev = d.detach()
    
    def _update_loss_change_history(self, delta_L):
        """更新损失变化历史缓冲区"""
        # 循环缓冲区
        self.loss_change_history[self.history_index] = delta_L.detach()
        self.history_index = (self.history_index + 1) % self.cov_history_size
        self.history_count = min(self.history_count + 1, self.cov_history_size)
    
    def _compute_covariance_penalty(self):
        """计算基于任务间协方差的惩罚项"""
        if self.history_count < 2:
            return torch.zeros(self.n_tasks, device=self.device)
        
        # 统一切片操作获取历史数据
        # 当history_count等于cov_history_size时，切片会返回整个缓冲区
        history_data = self.loss_change_history[:self.history_count]
        
        # 计算协方差矩阵 (高效向量化实现)
        # 减去均值
        centered_data = history_data - history_data.mean(dim=0, keepdim=True)
        
        # 计算协方差矩阵: C_ij = Cov(ΔL_i, ΔL_j)
        cov_matrix = (centered_data.t() @ centered_data) / (self.history_count - 1)
        
        # 创建掩码矩阵，对角线元素为0（排除自身协方差）
        mask = ~torch.eye(self.n_tasks, dtype=torch.bool, device=self.device)
        
        # 计算所有任务对的负协方差部分
        neg_cov = torch.minimum(cov_matrix, torch.zeros_like(cov_matrix))
        
        # 应用掩码并按行求和，然后乘以gamma3
        penalty = self.gamma3 * (neg_cov * mask).sum(dim=1)
        
        return penalty


class ECO_FAMO(WeightMethod):
    """
    ECO_FAMO (Unified Equation Version)
    
    Formula:
        rho_i = Cov(l_i, L_famo) / (Std(l_i) * Std(L_famo))
        L_total = L_famo - lambda * sum(rho_i)
    
    Unified Behavior:
        - Calculates correlation graph at every step.
        - If lambda = 0.0, the gradient from the correlation term is exactly zero,
          mathematically falling back to pure FAMO dynamics.
    """
    def __init__(
        self,
        n_tasks: int,
        device: torch.device,
        gamma: float = 1e-5,
        w_lr: float = 0.025,
        lambda_: float = 0.1,
        history_size: int = 10,
        eps: float = 1e-8,
        max_norm: float = 1.0,
    ):
        super().__init__(n_tasks, device=device)
        # ---------- FAMO Base Parameters ----------
        self.min_losses = torch.zeros(n_tasks, device=device)
        self.w = torch.zeros(n_tasks, device=device, requires_grad=True)
        self.w_opt = torch.optim.Adam([self.w], lr=w_lr, weight_decay=gamma)
        
        # ---------- ECO_FAMO Parameters ----------
        self.lambda_ = lambda_
        self.eps = eps
        self.max_norm = max_norm
        
        # History buffers (T steps of K tasks)
        self.loss_hist = deque(maxlen=history_size)
        self.weighted_loss_hist = deque(maxlen=history_size)

    def set_min_losses(self, losses):
        self.min_losses = losses.detach()

    # --------------------------------------------------
    # Correlation Calculation (Equation Implementation)
    # --------------------------------------------------
    def _calc_rho(self, current_losses, current_weighted_loss):
        """
        Calculates rho_i based on the provided formula:
        rho_i = cov(Delta l_i, Delta L) / sqrt(var(Delta l_i) * var(Delta L))
        """
        # 1. Handle insufficient history (Cold start)
        # If history is empty, correlation is undefined (or 0).
        # We return a zero tensor with grad attached to inputs to maintain graph connectivity if needed,
        # though effectively it's a constant.
        if len(self.loss_hist) < 2:
            return torch.zeros(self.n_tasks, device=current_losses.device)

        # 2. Prepare Data: History (Detached) + Current (Differentiable)
        # Stack history: [T, K]
        h_losses = torch.stack(list(self.loss_hist), dim=0) 
        # Stack weighted history: [T]
        h_L = torch.stack(list(self.weighted_loss_hist), dim=0)

        # Concatenate current step to form the full window of size T+1
        # all_losses: [T+1, K]
        all_losses = torch.cat([h_losses, current_losses.unsqueeze(0)], dim=0)
        # all_L: [T+1]
        all_L = torch.cat([h_L, current_weighted_loss.unsqueeze(0)], dim=0)

        # 3. Calculate Deltas (Deviations from mean)
        # Delta l_i = l_i - mean(l_i)
        # Delta L   = L   - mean(L)
        # Mean is calculated over the time dimension (dim=0)
        mean_losses = all_losses.mean(dim=0, keepdim=True) # [1, K]
        mean_L = all_L.mean(dim=0, keepdim=True)           # [1]

        delta_li = all_losses - mean_losses # [T+1, K]
        delta_L  = all_L - mean_L           # [T+1]

        # 4. Calculate Variance and Covariance
        # Using biased estimator (denominator N) consistent with Pearson formula
        # var(Delta L)
        var_L = (delta_L ** 2).mean(dim=0)  # Scalar
        # var(Delta l_i)
        var_li = (delta_li ** 2).mean(dim=0) # [K]
        
        # cov(Delta l_i, Delta L)
        # Expand delta_L to [T+1, 1] to broadcast against [T+1, K]
        cov = (delta_li * delta_L.unsqueeze(1)).mean(dim=0) # [K]

        # 5. Calculate Rho (Correlation Coefficient)
        # Add eps to denominator for numerical stability
        denominator = torch.sqrt(var_li * var_L) + self.eps
        rho = cov / denominator # [K]

        return rho

    # --------------------------------------------------
    # Forward
    # --------------------------------------------------
    def get_weighted_loss(self, losses, **kwargs):
        # [FAMO Phase]
        self.prev_loss = losses.detach() # Store for update step
        
        z = F.softmax(self.w, dim=-1)
        D = losses - self.min_losses + self.eps
        c = (z / D).sum().detach()
        famo_loss = (D.log() * z / c).sum()

        # [ECO_FAMO Phase - Unified Framework]
        # Always calculate rho, regardless of lambda value.
        rho = self._calc_rho(losses, famo_loss)
        
        # Apply the formula: L_tot = L - lambda * sum(rho)
        # If lambda_ is 0, this subtracts 0, resulting in famo_loss exactly.
        # But the computational graph for rho is still constructed.
        corr_term = rho.sum()
        total_loss = famo_loss - self.lambda_ * corr_term

        return total_loss, {
            "weights": z,
            "logits": self.w.detach().clone(),
            "rho": rho.detach(),
            "corr_term": corr_term.detach()
        }

    # --------------------------------------------------
    # Update (Standard FAMO)
    # --------------------------------------------------
    def update(self, curr_loss):
        if not hasattr(self, "prev_loss"):
            return

        # FAMO Delta Calculation: log(prev - min) - log(curr - min)
        delta = (self.prev_loss - self.min_losses + self.eps).log() - \
                (curr_loss      - self.min_losses + self.eps).log()

        with torch.enable_grad():
            grad_w = torch.autograd.grad(
                F.softmax(self.w, dim=-1),
                self.w,
                grad_outputs=delta.detach(),
            )[0]

        self.w_opt.zero_grad()
        self.w.grad = grad_w
        self.w_opt.step()

        # Update History (Detached)
        # We do this after the step so it doesn't interfere with the current graph,
        # but prepares for the next iteration's correlation calc.
        with torch.no_grad():
            self.loss_hist.append(curr_loss.detach())
            # Re-calculate weighted loss with current weights for history consistency
            current_w_loss = (F.softmax(self.w, -1) * curr_loss).sum()
            self.weighted_loss_hist.append(current_w_loss.detach())


class FairGrad(WeightMethod):
    def __init__(self, n_tasks, device: torch.device, alpha=1.0, max_norm=1.0):
        super().__init__(n_tasks, device=device)
        self.alpha = alpha
        self.max_norm = max_norm

    def get_weighted_loss(
        self,
        losses,
        shared_parameters,
        **kwargs,
    ):
        """
        Parameters
        ----------
        losses :
        shared_parameters : shared parameters
        kwargs :
        Returns
        -------
        """
        # NOTE: we allow only shared params for now. Need to see paper for other options.
        grad_dims = []
        for param in shared_parameters:
            grad_dims.append(param.data.numel())
        grads = torch.Tensor(sum(grad_dims), self.n_tasks).to(self.device)

        for i in range(self.n_tasks):
            if i < self.n_tasks - 1:
                losses[i].backward(retain_graph=True)
            else:
                losses[i].backward()
            self.grad2vec(shared_parameters, grads, grad_dims, i)
            # multi_task_model.zero_grad_shared_modules()
            for p in shared_parameters:
                p.grad = None

        g, GTG, w_cpu = self.fairgrad(grads, alpha=self.alpha)
        self.overwrite_grad(shared_parameters, g, grad_dims)
        return GTG, w_cpu

    def fairgrad(self, grads, alpha=1.0):
        GG = grads.t().mm(grads).cpu()  # [num_tasks, num_tasks]

        x_start = np.ones(self.n_tasks) / self.n_tasks
        A = GG.data.cpu().numpy()

        def objfn(x):
            # return np.power(np.dot(A, x), alpha) - 1 / x
            return np.dot(A, x) - np.power(1 / x, 1 / alpha)

        res = least_squares(objfn, x_start, bounds=(0, np.inf))
        w_cpu = res.x
        ww = torch.Tensor(w_cpu).to(grads.device)
        g = (grads * ww.view(1, -1)).sum(1)
        return g, GG.data.cpu().numpy(), w_cpu

    @staticmethod
    def grad2vec(shared_params, grads, grad_dims, task):
        # store the gradients
        grads[:, task].fill_(0.0)
        cnt = 0
        # for mm in m.shared_modules():
        #     for p in mm.parameters():

        for param in shared_params:
            grad = param.grad
            if grad is not None:
                grad_cur = grad.data.detach().clone()
                beg = 0 if cnt == 0 else sum(grad_dims[:cnt])
                en = sum(grad_dims[: cnt + 1])
                grads[beg:en, task].copy_(grad_cur.data.view(-1))
            cnt += 1

    def overwrite_grad(self, shared_parameters, newgrad, grad_dims):
        newgrad = newgrad * self.n_tasks  # to match the sum loss
        cnt = 0

        # for mm in m.shared_modules():
        #     for param in mm.parameters():
        for param in shared_parameters:
            beg = 0 if cnt == 0 else sum(grad_dims[:cnt])
            en = sum(grad_dims[: cnt + 1])
            this_grad = newgrad[beg:en].contiguous().view(param.data.size())
            param.grad = this_grad.data.clone()
            cnt += 1

    def backward(
        self,
        losses: torch.Tensor,
        parameters: Union[List[torch.nn.parameter.Parameter], torch.Tensor] = None,
        shared_parameters: Union[
            List[torch.nn.parameter.Parameter], torch.Tensor
        ] = None,
        task_specific_parameters: Union[
            List[torch.nn.parameter.Parameter], torch.Tensor
        ] = None,
        **kwargs,
    ):
        GTG, w = self.get_weighted_loss(losses, shared_parameters)
        if self.max_norm > 0:
            torch.nn.utils.clip_grad_norm_(shared_parameters, self.max_norm)
        return None, {"GTG": GTG, "weights": w}  # NOTE: to align with all other weight methods


class ConsMTL(WeightMethod):
    """
    ConsMTL (Consistent Multi-Task Learning) method.
    This method models MTL as a bi-level optimization problem (Qin et al., "Towards Consistent
    Multi-Task Learning", CVPR 2025): the upper level aggregates task gradients on shared
    parameters into a joint update vector that minimizes gradient conflicts, while the lower
    level adds an extra loss on task-specific parameters that guides the per-task gradients of
    the shared parameters to converge towards that joint update vector.
    
    Args:
        n_tasks: Number of tasks
        device: Torch device
        max_norm: Maximum norm for gradient clipping
        lambda_: Regularization parameter for the consistency loss
    """
    def __init__(self, n_tasks, device: torch.device, max_norm=1.0, lambda_=1):
        super().__init__(n_tasks, device=device)
        self.max_norm = max_norm
        self.lambda_ = lambda_
        # MTLlib版本中有: print(self.lambda_) 【FAIRGRAD特有：移除了打印语句】

    def get_weighted_loss(
        self,
        losses,
        shared_parameters,
        task_specific_parameters,
        last_shared_parameters,
        representation,
        **kwargs,
    ):
        """
        Calculate weighted loss using ConsMTL algorithm with consistency regularization.
        
        Parameters:
        ----------
        losses : Task losses
        shared_parameters : Shared parameters of the model
        task_specific_parameters : Task-specific parameters
        last_shared_parameters : Last shared layer parameters
        representation : Shared representation (list of task-specific representations)
        
        Returns:
        -------
        GTG matrix and computed weights
        """
        # Compute gradient dimensions
        grad_dims = []

        # Use representation as list of task-specific representations
        #z_list = representation
        # For qm9 and celeba: if representation is not a list, repeat it n_tasks times
        z_list = [representation for _ in range(self.n_tasks)]

        # Initialize gradient storage
        for param in shared_parameters:
            grad_dims.append(param.data.numel())
        grads = torch.Tensor(sum(grad_dims), self.n_tasks).to(self.device)
        
        # Calculate delta_i = ∂l_i/∂z_i for each task
        delta_is = []
        grad_list = []
        for l_i, z_i in zip(losses, z_list):
            delta_i = torch.autograd.grad(l_i, z_i, retain_graph=True, create_graph=True)[0]
            flattened_shared_grad = torch.cat([g.view(-1) for g in delta_i])
            grad_list.append(flattened_shared_grad)
            delta_is.append(delta_i)

        # Compute gradients for shared parameters
        num_tasks = len(losses)  
        params_per_task = len(task_specific_parameters) // num_tasks 

        for i in range(self.n_tasks):
            l_i = losses[i]
            shared_grads = torch.autograd.grad(l_i, shared_parameters, retain_graph=True)
            self.grad2vec(shared_grads, grads, grad_dims, i)

        # Compute gradient inner product matrix
        GG = grads.t().mm(grads).cpu()  # [num_tasks, num_tasks]
        
        # Solve for weights using least squares
        x_start = np.ones(self.n_tasks) / self.n_tasks
        A = GG.data.cpu().numpy()
        
        def objfn(x):
            return np.dot(A, x) - np.power(1 / x, 0.5)

        res = least_squares(objfn, x_start, bounds=(0, np.inf))
        w_cpu = res.x
        ww = torch.Tensor(w_cpu).to(grads.device)
        
        # Compute weighted gradient
        g = (grads * ww.view(1, -1)).sum(1)
        GTG = GG.data.cpu().numpy()

        # Compute the joint update vector (consistency target)
        delta = sum([delta_i * w_cpu[i] for i, delta_i in enumerate(delta_is)]).detach()
        
        # Overwrite gradients for shared parameters
        self.overwrite_grad(shared_parameters, g, grad_dims)

        # Apply consistency regularization to task-specific parameters
        for i in range(self.n_tasks):
            l_i = losses[i]
            delta_i = delta_is[i]
            z_i = z_list[i]

            # Get task-specific parameters
            theta_i = task_specific_parameters[i * params_per_task : (i + 1) * params_per_task]

            # Compute extra loss term for consistency regularization
            L_extra_i = -self.lambda_ * torch.dot(delta_i.view(-1), delta.view(-1))

            # Compute gradients for task-specific parameters
            g1 = torch.autograd.grad(l_i, theta_i, retain_graph=True)
            g2 = torch.autograd.grad(L_extra_i, theta_i, retain_graph=True)
            
            # Normalize and apply consistency gradients
            norm1 = torch.norm(torch.cat([torch.flatten(g) for g in g1]))
            for p, g in zip(theta_i, g2):
                p.grad = g
            torch.nn.utils.clip_grad_norm_(theta_i, 0.1 * norm1)
            
            # Combine with original gradients
            for p, g in zip(theta_i, g1):
                p.grad += g

        return GTG, w_cpu

    @staticmethod
    def grad2vec(shared_grads, grads, grad_dims, task):
        """Convert gradients to vector form"""
        grads[:, task].fill_(0.0)
        cnt = 0

        for grad in shared_grads:
            if grad is not None:
                grad_cur = grad.data.detach().clone()
                beg = 0 if cnt == 0 else sum(grad_dims[:cnt])
                en = sum(grad_dims[: cnt + 1])
                grads[beg:en, task].copy_(grad_cur.data.view(-1))
            cnt += 1

    def overwrite_grad(self, shared_parameters, newgrad, grad_dims):
        """Overwrite model gradients with computed gradients"""
        newgrad = newgrad * self.n_tasks  # to match the sum loss
        cnt = 0

        for param in shared_parameters:
            beg = 0 if cnt == 0 else sum(grad_dims[:cnt])
            en = sum(grad_dims[: cnt + 1])
            this_grad = newgrad[beg:en].contiguous().view(param.data.size())
            param.grad = this_grad.data.clone()
            cnt += 1

    def backward(
        self,
        losses: torch.Tensor,
        parameters: Union[List[torch.nn.parameter.Parameter], torch.Tensor] = None,
        shared_parameters: Union[
            List[torch.nn.parameter.Parameter], torch.Tensor
        ] = None,
        task_specific_parameters: Union[
            List[torch.nn.parameter.Parameter], torch.Tensor
        ] = None,
        last_shared_parameters=None,
        representation=None,
        **kwargs,
    ):
        """Backward pass with ConsMTL weight adjustment"""
        GTG, w = self.get_weighted_loss(losses, shared_parameters, task_specific_parameters, 
                                       last_shared_parameters, representation, **kwargs)
        if self.max_norm > 0:
            torch.nn.utils.clip_grad_norm_(shared_parameters, self.max_norm)
        return None, {"GTG": GTG, "weights": w}  # Align with other weight methods


class _GO4AlignBase:
    def __init__(self, n_tasks: int, device: torch.device):
        super().__init__()
        self.n_tasks = n_tasks
        self.device = device

    @abstractmethod
    def get_weighted_loss(
        self,
        losses: torch.Tensor,
        shared_parameters: Union[List[torch.nn.parameter.Parameter], torch.Tensor],
        task_specific_parameters: Union[
            List[torch.nn.parameter.Parameter], torch.Tensor
        ],
        last_shared_parameters: Union[List[torch.nn.parameter.Parameter], torch.Tensor],
        representation: Union[torch.nn.parameter.Parameter, torch.Tensor],
        **kwargs,
    ):
        pass

    def backward(
        self,
        losses: torch.Tensor,
        shared_parameters: Union[
            List[torch.nn.parameter.Parameter], torch.Tensor
        ] = None,
        task_specific_parameters: Union[
            List[torch.nn.parameter.Parameter], torch.Tensor
        ] = None,
        last_shared_parameters: Union[
            List[torch.nn.parameter.Parameter], torch.Tensor
        ] = None,
        representation: Union[List[torch.nn.parameter.Parameter], torch.Tensor] = None,
        **kwargs,
    ) -> Tuple[Union[torch.Tensor, None], Union[dict, None]]:
        """

        Parameters
        ----------
        losses :
        shared_parameters :
        task_specific_parameters :
        last_shared_parameters : parameters of last shared layer/block
        representation : shared representation
        kwargs :

        Returns
        -------
        Loss, extra outputs
        """
        loss, extra_outputs = self.get_weighted_loss(
            losses=losses,
            shared_parameters=shared_parameters,
            task_specific_parameters=task_specific_parameters,
            last_shared_parameters=last_shared_parameters,
            representation=representation,
            **kwargs,
        )
        loss.backward()
        return loss, extra_outputs

    def __call__(
        self,
        losses: torch.Tensor,
        shared_parameters: Union[
            List[torch.nn.parameter.Parameter], torch.Tensor
        ] = None,
        task_specific_parameters: Union[
            List[torch.nn.parameter.Parameter], torch.Tensor
        ] = None,
        **kwargs,
    ):
        return self.backward(
            losses=losses,
            shared_parameters=shared_parameters,
            task_specific_parameters=task_specific_parameters,
            **kwargs,
        )

    def parameters(self) -> List[torch.Tensor]:
        """return learnable parameters"""
        return []


class GO4ALIGN(_GO4AlignBase):
    def __init__(
            self,
            n_tasks: int,
            device: torch.device,
            num_groups: int,
            task_weights: Union[List[float], torch.Tensor] = None,
            robust_step_size: float = 0.0001,
            max_norm: float = 1.0,
    ):
        super().__init__(n_tasks, device=device)
        self.n_tasks = n_tasks
        self.device = device
        if task_weights is None:
            task_weights = torch.ones((n_tasks,))
        if not isinstance(task_weights, torch.Tensor):
            task_weights = torch.tensor(task_weights)
        assert len(task_weights) == n_tasks
        self.task_weights = task_weights.to(device)

        self.adv_probs = torch.ones(n_tasks).to(device) / n_tasks
        self.robust_step_size = robust_step_size
        self.num_groups = num_groups

    def get_weighted_loss(self, losses, **kwargs):
        adjusted_loss = losses.detach()
        
        # 添加数值稳定性保护
        adjusted_loss = torch.clamp(adjusted_loss, min=1e-8, max=1e8)
        
        scale = adjusted_loss.sum() / adjusted_loss
        # 防止scale出现过大值
        scale = torch.clamp(scale, min=1e-8, max=1e8)
        
        self.adv_probs = self.adv_probs * torch.exp(- self.robust_step_size * adjusted_loss)
        # 防止adv_probs出现零或无穷
        self.adv_probs = torch.clamp(self.adv_probs, min=1e-8, max=1e8)
        self.adv_probs = self.adv_probs / (self.adv_probs.sum() + 1e-8)
        
        weight = scale * self.adv_probs
        # 防止weight出现零或无穷
        weight = torch.clamp(weight, min=1e-8, max=1e8)

        # 新增：权重归一化处理，确保数值范围在[0,1]之间
        weight_min = weight.min()
        weight_max = weight.max()
        if weight_max - weight_min > 1e-8:  # 避免除零
            weight = (weight - weight_min) / (weight_max - weight_min)
        else:
            weight = torch.ones_like(weight) / self.n_tasks

        weight = weight.unsqueeze(1)

        if self.num_groups >=2:
            cluster_ids_x, cluster_centers = kmeans(X=weight, num_clusters=self.num_groups, distance='euclidean', device=self.device)
            mask = torch.zeros(self.n_tasks, self.num_groups).to(self.device)
            cluster_ids = cluster_ids_x.unsqueeze(1).to(self.device)
            cluster_centers = cluster_centers.to(self.device)
            mask.scatter_(1, cluster_ids, 1)
            kmeans_weight = torch.mm(mask,cluster_centers).squeeze(1)

        elif self.num_groups == 1:
            kmeans_weight = torch.ones(self.n_tasks).to(self.device)
            kmeans_weight = kmeans_weight * torch.mean(weight)

        loss = torch.sum(losses * kmeans_weight)
        return loss, dict(weights=torch.cat([kmeans_weight]))


class ADC_GO4ALIGN(_GO4AlignBase):
    """
    GO4ALIGN with Covariance Penalty (GO4ALIGN-Cov)
    在GO4ALIGN基础上添加了任务协方差惩罚项
    """
    def __init__(
            self,
            n_tasks: int,
            device: torch.device,
            num_groups: int,
            task_weights: Union[List[float], torch.Tensor] = None,
            robust_step_size: float = 0.0001,
            max_norm: float = 1.0,
            # --- 新增参数 ---
            gamma3: float = 1.0,        # 惩罚强度
            cov_history_size: int = 10  # 协方差历史窗口
    ):
        super().__init__(n_tasks, device=device)
        self.n_tasks = n_tasks
        self.device = device
        self.max_norm = max_norm
        if task_weights is None:
            task_weights = torch.ones((n_tasks,))
        if not isinstance(task_weights, torch.Tensor):
            task_weights = torch.tensor(task_weights)
        assert len(task_weights) == n_tasks
        self.task_weights = task_weights.to(device)

        self.adv_probs = torch.ones(n_tasks).to(device) / n_tasks
        self.robust_step_size = robust_step_size
        self.num_groups = num_groups
        # 协方差惩罚相关参数
        self.gamma3 = gamma3
        self.cov_history_size = cov_history_size
        
        # 历史缓冲区
        self.loss_change_history = torch.zeros(cov_history_size, n_tasks).to(device)
        self.history_ptr = 0
        self.history_len = 0
        
        self.prev_loss = None

    def _update_history(self, curr_loss):
        """计算 Log-Delta 并更新历史缓冲区"""
        if self.prev_loss is None:
            self.prev_loss = curr_loss.detach()
            return

        # 计算对数损失变化量: log(L_prev) - log(L_curr)
        # 加上 1e-8 防止 log(0)
        delta_L = (self.prev_loss + 1e-8).log() - (curr_loss.detach() + 1e-8).log()
        
        # 更新循环缓冲区
        self.loss_change_history[self.history_ptr] = delta_L.detach()
        self.history_ptr = (self.history_ptr + 1) % self.cov_history_size
        self.history_len = min(self.history_len + 1, self.cov_history_size)
        
        self.prev_loss = curr_loss.detach()

    def _compute_covariance_penalty(self):
        """向量化计算协方差惩罚项"""
        if self.history_len < 2:
            return torch.zeros(self.n_tasks, device=self.device)
        
        # 1. 获取有效历史数据 [N, M]
        valid_history = self.loss_change_history[:self.history_len]
        
        # 2. 计算中心化数据
        centered = valid_history - valid_history.mean(dim=0, keepdim=True)
        
        # 3. 计算协方差矩阵 [M, M]
        # 注意：分母是 N-1 (无偏估计)
        cov_matrix = (centered.T @ centered) / (self.history_len - 1)
        
        # 4. 计算惩罚项
        # 创建对角线掩码 (排除任务自身的方差)
        mask = ~torch.eye(self.n_tasks, dtype=torch.bool, device=self.device)
        # 只取负协方差 (冲突)
        min_cov = torch.minimum(cov_matrix, torch.tensor(0.0, device=self.device))
        
        # sum_{j!=i} min(0, Cov_ij)
        penalty = self.gamma3 * (min_cov * mask.float()).sum(dim=1)
        
        return penalty

    def get_weighted_loss(self, losses, **kwargs):
        adjusted_loss = losses.detach()
        
        # --- 步骤 1: 更新历史并计算惩罚 ---
        self._update_history(adjusted_loss)
        penalty = self._compute_covariance_penalty()
        
        # --- 步骤 2: 计算基础指标 ---
        scale = adjusted_loss.sum() / adjusted_loss
        self.adv_probs = self.adv_probs * torch.exp(- self.robust_step_size * adjusted_loss)
        self.adv_probs = self.adv_probs / (self.adv_probs.sum())
        
        # 组合得到基础特征权重，应用协方差惩罚
        weight = scale * self.adv_probs * torch.exp(penalty)

        # --- 步骤 3: K-Means 聚类平滑 ---
        weight = weight.unsqueeze(1)
        if self.num_groups >=2:
            cluster_ids_x, cluster_centers = kmeans(X=weight, num_clusters=self.num_groups, distance='euclidean', device=self.device)
            mask = torch.zeros(self.n_tasks, self.num_groups).to(self.device)
            cluster_ids = cluster_ids_x.unsqueeze(1).to(self.device)
            cluster_centers = cluster_centers.to(self.device)
            mask.scatter_(1, cluster_ids, 1)
            kmeans_weight = torch.mm(mask,cluster_centers).squeeze(1)

        elif self.num_groups == 1:
            kmeans_weight = torch.ones(self.n_tasks).to(self.device)
            kmeans_weight = kmeans_weight * torch.mean(weight)

        # 计算最终加权 Loss
        loss = torch.sum(losses * kmeans_weight)
        return loss, dict(weights=torch.cat([kmeans_weight]))


class ECO_GO4ALIGN(_GO4AlignBase):
    """
    GO4Align with ECO co-aligned correlation penalty (ECO-GO4Align).

    这是 ECO 框架 (Efficient Co-aligned Optimization) 与 GO4Align 的结合，
    对应论文 ECO 附录 Algorithm 2。上层沿用 GO4Align 的自适应分组 + 风险引导
    加权得到聚类权重 (omega_t, G_t)，下层引入相关系数代理 rho_i 作为
    de-conflicting 正则项。

    Formula (对应 Algorithm 2, Eq. 7/9):
        L_go4align = sum_i (omega_t G_t)_i * l_i         # GO4Align 聚类加权损失
        rho_i      = Corr(Delta l_i, Delta L)            # 与 ECO_LS/ECO_FAMO 一致
        L_total    = L_go4align - lambda * sum_i rho_i

    当 lambda_ = 0.0 时，相关项梯度恒为 0，退化为纯 GO4Align。
    rho_i 的计算方式与 ECO_LS / ECO_FAMO 中的 ``_calc_rho`` 完全一致
    （历史缓冲区 detach，仅当前步可微）。
    """
    def __init__(
            self,
            n_tasks: int,
            device: torch.device,
            num_groups: int,
            task_weights: Union[List[float], torch.Tensor] = None,
            robust_step_size: float = 0.0001,
            max_norm: float = 1.0,
            # --- ECO 相关系数惩罚参数 ---
            lambda_: float = 0.1,
            history_size: int = 10,
            eps: float = 1e-8,
    ):
        super().__init__(n_tasks, device=device)
        self.n_tasks = n_tasks
        self.device = device
        self.max_norm = max_norm
        if task_weights is None:
            task_weights = torch.ones((n_tasks,))
        if not isinstance(task_weights, torch.Tensor):
            task_weights = torch.tensor(task_weights)
        assert len(task_weights) == n_tasks
        self.task_weights = task_weights.to(device)

        # ---------- GO4Align 基础参数 ----------
        self.adv_probs = torch.ones(n_tasks).to(device) / n_tasks
        self.robust_step_size = robust_step_size
        self.num_groups = num_groups

        # ---------- ECO 相关系数惩罚参数 ----------
        self.lambda_ = lambda_
        self.eps = eps
        self.loss_hist = deque(maxlen=history_size)
        self.weighted_loss_hist = deque(maxlen=history_size)

    def _calc_rho(self, current_losses, current_weighted_loss):
        """
        计算相关系数 rho_i = Cov(Delta l_i, Delta L) / (Std(Delta l_i) * Std(Delta L))
        与 ECO_LS / ECO_FAMO 的实现保持一致。
        """
        if len(self.loss_hist) < 2:
            return torch.zeros(self.n_tasks, device=current_losses.device)

        h_losses = torch.stack(list(self.loss_hist), dim=0)
        h_L = torch.stack(list(self.weighted_loss_hist), dim=0)

        all_losses = torch.cat([h_losses, current_losses.unsqueeze(0)], dim=0)
        all_L = torch.cat([h_L, current_weighted_loss.unsqueeze(0)], dim=0)

        mean_losses = all_losses.mean(dim=0, keepdim=True)
        mean_L = all_L.mean(dim=0, keepdim=True)

        delta_li = all_losses - mean_losses
        delta_L = all_L - mean_L

        var_L = (delta_L ** 2).mean(dim=0)
        var_li = (delta_li ** 2).mean(dim=0)
        cov = (delta_li * delta_L.unsqueeze(1)).mean(dim=0)

        denominator = torch.sqrt(var_li * var_L) + self.eps
        rho = cov / denominator

        return rho

    def get_weighted_loss(self, losses, **kwargs):
        # ---------- GO4Align 上层：聚类加权 ----------
        adjusted_loss = losses.detach()

        # 数值稳定性保护
        adjusted_loss = torch.clamp(adjusted_loss, min=1e-8, max=1e8)

        scale = adjusted_loss.sum() / adjusted_loss
        scale = torch.clamp(scale, min=1e-8, max=1e8)

        self.adv_probs = self.adv_probs * torch.exp(- self.robust_step_size * adjusted_loss)
        self.adv_probs = torch.clamp(self.adv_probs, min=1e-8, max=1e8)
        self.adv_probs = self.adv_probs / (self.adv_probs.sum() + 1e-8)

        weight = scale * self.adv_probs
        weight = torch.clamp(weight, min=1e-8, max=1e8)

        # 权重归一化到 [0, 1]
        weight_min = weight.min()
        weight_max = weight.max()
        if weight_max - weight_min > 1e-8:
            weight = (weight - weight_min) / (weight_max - weight_min)
        else:
            weight = torch.ones_like(weight) / self.n_tasks

        weight = weight.unsqueeze(1)

        if self.num_groups >= 2:
            cluster_ids_x, cluster_centers = kmeans(X=weight, num_clusters=self.num_groups, distance='euclidean', device=self.device)
            mask = torch.zeros(self.n_tasks, self.num_groups).to(self.device)
            cluster_ids = cluster_ids_x.unsqueeze(1).to(self.device)
            cluster_centers = cluster_centers.to(self.device)
            mask.scatter_(1, cluster_ids, 1)
            kmeans_weight = torch.mm(mask, cluster_centers).squeeze(1)

        elif self.num_groups == 1:
            kmeans_weight = torch.ones(self.n_tasks).to(self.device)
            kmeans_weight = kmeans_weight * torch.mean(weight)

        # GO4Align 聚类加权损失（对 losses 可微，kmeans_weight 已 detach）
        go4align_loss = torch.sum(losses * kmeans_weight)

        # ---------- ECO 下层：相关系数惩罚 ----------
        rho = self._calc_rho(losses, go4align_loss)
        corr_term = rho.sum()

        # L_total = L_go4align - lambda * sum(rho)
        total_loss = go4align_loss - self.lambda_ * corr_term

        # 更新历史缓冲区（detach，供下一步计算相关系数）
        self.loss_hist.append(losses.detach())
        self.weighted_loss_hist.append(go4align_loss.detach())

        return total_loss, dict(
            weights=torch.cat([kmeans_weight]),
            rho=rho.detach(),
            corr_term=corr_term.detach(),
        )


class _ConsCityBase(ABC):
    def __init__(self, n_tasks: int, device: torch.device, max_norm=1.0):
        super().__init__()
        self.n_tasks = n_tasks
        self.device = device
        self.max_norm = max_norm

    @abstractmethod
    def get_weighted_loss(
        self,
        losses: torch.Tensor,
        shared_parameters: Union[List[torch.nn.parameter.Parameter], torch.Tensor],
        task_specific_parameters: Union[
            List[torch.nn.parameter.Parameter], torch.Tensor
        ],
        last_shared_parameters: Union[List[torch.nn.parameter.Parameter], torch.Tensor],
        representation: Union[torch.nn.parameter.Parameter, torch.Tensor],
        **kwargs,
    ):
        pass
    
    def parameters(self) -> List[torch.Tensor]:
        """return learnable parameters"""
        return []

    def backward(
        self,
        losses: torch.Tensor,
        parameters: Union[List[torch.nn.parameter.Parameter], torch.Tensor] = None,
        shared_parameters: Union[
            List[torch.nn.parameter.Parameter], torch.Tensor
        ] = None,
        task_specific_parameters: Union[
            List[torch.nn.parameter.Parameter], torch.Tensor
        ] = None,
        last_shared_parameters=None,
        representation=None,
        **kwargs,
    ):
        GTG, w = self.get_weighted_loss(losses, shared_parameters, task_specific_parameters, 
                                       last_shared_parameters, representation, **kwargs)
        if self.max_norm > 0:
            torch.nn.utils.clip_grad_norm_(shared_parameters, self.max_norm)
        return None, {"GTG": GTG, "weights": w}


class ConsMTLCity(_ConsCityBase):
    """
    ConsMTL (Consistent Multi-Task Learning) method specifically for Cityscapes dataset.
    Modified gradient clipping: [0.05, 0] for semantic segmentation and depth estimation tasks.
    
    Args:
        n_tasks: Number of tasks
        device: Torch device
        max_norm: Maximum norm for gradient clipping
        lambda_: Regularization parameter for the consistency loss
    """
    def __init__(self, n_tasks, device: torch.device, max_norm=1.0, lambda_=1):
        super().__init__(n_tasks, device=device)
        self.max_norm = max_norm
        self.lambda_ = lambda_
        
    

    def get_weighted_loss(
        self,
        losses,
        shared_parameters,
        task_specific_parameters,
        last_shared_parameters,
        representation,
        **kwargs,
    ):
        """
        Calculate weighted loss using ConsMTL algorithm with consistency regularization.
        Specifically modified for Cityscapes dataset with task-specific gradient clipping.
        
        Parameters:
        ----------
        losses : Task losses
        shared_parameters : Shared parameters of the model
        task_specific_parameters : Task-specific parameters
        last_shared_parameters : Last shared layer parameters
        representation : Shared representation (list of task-specific representations)
        
        Returns:
        -------
        GTG matrix and computed weights
        """
        # Compute gradient dimensions
        grad_dims = []

        # Use representation as list of task-specific representations
        z_list = representation

        # Initialize gradient storage
        for param in shared_parameters:
            grad_dims.append(param.data.numel())
        grads = torch.Tensor(sum(grad_dims), self.n_tasks).to(self.device)
        
        # Calculate delta_i = ∂l_i/∂z_i for each task
        delta_is = []
        grad_list = []
        for l_i, z_i in zip(losses, z_list):
            delta_i = torch.autograd.grad(l_i, z_i, retain_graph=True, create_graph=True)[0]
            flattened_shared_grad = torch.cat([g.view(-1) for g in delta_i])
            grad_list.append(flattened_shared_grad)
            delta_is.append(delta_i)

        # Compute gradients for shared parameters
        num_tasks = len(losses)  
        params_per_task = len(task_specific_parameters) // num_tasks 

        for i in range(self.n_tasks):
            l_i = losses[i]
            shared_grads = torch.autograd.grad(l_i, shared_parameters, retain_graph=True)
            self.grad2vec(shared_grads, grads, grad_dims, i)

        # Compute gradient inner product matrix
        GG = grads.t().mm(grads).cpu()  # [num_tasks, num_tasks]
        
        # Solve for weights using least squares
        x_start = np.ones(self.n_tasks) / self.n_tasks
        A = GG.data.cpu().numpy()
        
        def objfn(x):
            return np.dot(A, x) - np.power(1 / x, 0.5)

        res = least_squares(objfn, x_start, bounds=(0, np.inf))
        w_cpu = res.x
        ww = torch.Tensor(w_cpu).to(grads.device)
        
        # Compute weighted gradient
        g = (grads * ww.view(1, -1)).sum(1)
        GTG = GG.data.cpu().numpy()

        # Compute the joint update vector (consistency target)
        delta = sum([delta_i * w_cpu[i] for i, delta_i in enumerate(delta_is)]).detach()
        
        # Overwrite gradients for shared parameters
        self.overwrite_grad(shared_parameters, g, grad_dims)

        # Apply consistency regularization to task-specific parameters
        for i in range(self.n_tasks):
            l_i = losses[i]
            delta_i = delta_is[i]
            z_i = z_list[i]

            # Get task-specific parameters
            theta_i = task_specific_parameters[i * params_per_task : (i + 1) * params_per_task]

            # Compute extra loss term for consistency regularization
            L_extra_i = -self.lambda_ * torch.dot(delta_i.view(-1), delta.view(-1))

            # Compute gradients for task-specific parameters
            g1 = torch.autograd.grad(l_i, theta_i, retain_graph=True)
            g2 = torch.autograd.grad(L_extra_i, theta_i, retain_graph=True)
            
            # Normalize and apply consistency gradients
            norm1 = torch.norm(torch.cat([torch.flatten(g) for g in g1]))
            for p, g in zip(theta_i, g2):
                p.grad = g
            
            # Modified gradient clipping for Cityscapes dataset
            # Task 0 (Semantic Segmentation): 0.05 * norm1
            # Task 1 (Depth Estimation): 0 (no extra gradient)
            if i == 0:  # Semantic Segmentation task
                torch.nn.utils.clip_grad_norm_(theta_i, 0.05 * norm1)
            else:  # Depth Estimation task
                torch.nn.utils.clip_grad_norm_(theta_i, 0.0)
            
            # Combine with original gradients
            for p, g in zip(theta_i, g1):
                p.grad += g

        return GTG, w_cpu

    @staticmethod
    def grad2vec(shared_grads, grads, grad_dims, task):
        """Convert gradients to vector form"""
        grads[:, task].fill_(0.0)
        cnt = 0

        for grad in shared_grads:
            if grad is not None:
                grad_cur = grad.data.detach().clone()
                beg = 0 if cnt == 0 else sum(grad_dims[:cnt])
                en = sum(grad_dims[: cnt + 1])
                grads[beg:en, task].copy_(grad_cur.data.view(-1))
            cnt += 1

    def overwrite_grad(self, shared_parameters, newgrad, grad_dims):
        """Overwrite model gradients with computed gradients"""
        newgrad = newgrad * self.n_tasks  # to match the sum loss
        cnt = 0

        for param in shared_parameters:
            beg = 0 if cnt == 0 else sum(grad_dims[:cnt])
            en = sum(grad_dims[: cnt + 1])
            this_grad = newgrad[beg:en].contiguous().view(param.data.size())
            param.grad = this_grad.data.clone()
            cnt += 1


class WeightMethods:
    def __init__(self, method: str, n_tasks: int, device: torch.device, **kwargs):
        """
        :param method: name of the weighting method (a key of ``METHODS``)
        """
        assert method in list(METHODS.keys()), f"unknown method {method}."
        self.method = METHODS[method](n_tasks=n_tasks, device=device, **kwargs)

    def get_weighted_loss(self, losses, **kwargs):
        return self.method.get_weighted_loss(losses, **kwargs)

    def backward(self, losses, **kwargs) -> Tuple[Union[torch.Tensor, None], Union[Dict, None]]:
        return self.method.backward(losses, **kwargs)

    def __ceil__(self, losses, **kwargs):
        return self.backward(losses, **kwargs)

    def parameters(self):
        return self.method.parameters()


METHODS = dict(
    stl=STL,
    ls=LinearScalarization,
    eco_ls=ECO_LS,
    uw=Uncertainty,
    eco_uw=ECO_UW,
    scaleinvls=ScaleInvariantLinearScalarization,
    rlw=RLW,
    dwa=DynamicWeightAverage,
    pcgrad=PCGrad,
    mgda=MGDA,
    graddrop=GradDrop,
    log_mgda=LOG_MGDA,
    cagrad=CAGrad,
    log_cagrad=LOG_CAGrad,
    imtl=IMTLG,
    log_imtl=LOG_IMTLG,
    nashmtl=NashMTL,
    famo=FAMO,
    adc_famo=ADC_FAMO,
    eco_famo=ECO_FAMO,
    fairgrad=FairGrad,
    consmtl=ConsMTL,
    cons_city=ConsMTLCity,
    go4align=GO4ALIGN,
    adc_go4align=ADC_GO4ALIGN,
    eco_go4align=ECO_GO4ALIGN,
)
