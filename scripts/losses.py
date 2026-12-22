"""Loss functions for multi-disease survival, focal classification, paired shifts, and counterfactuals."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LikelihoodLoss_Multihead(nn.Module):
    """Discrete-time negative log-likelihood for multi-disease survival heads."""

    def forward(self, hazard_rates, survival_probs, event_times, event_indicators):
        device = hazard_rates.device
        batch_size, num_diseases, max_followup = hazard_rates.shape
        total_loss = 0.0
        eps = 1e-8
        batch_indices = torch.arange(batch_size, device=device)

        for disease_idx in range(num_diseases):
            event_times_disease = event_times[:, disease_idx].long().clamp(0, max_followup - 1)
            event_indicators_disease = event_indicators[:, disease_idx]

            disease_hazard_rates = hazard_rates[:, disease_idx, :]
            disease_survival_probs = survival_probs[:, disease_idx, :]

            surv_t_minus_1 = torch.where(
                event_times_disease > 0,
                disease_survival_probs[batch_indices, (event_times_disease - 1).clamp(min=0)],
                torch.ones_like(event_times_disease, dtype=torch.float, device=device),
            )
            surv_T = disease_survival_probs[batch_indices, event_times_disease]

            survival_at_event = torch.where(event_indicators_disease.bool(), surv_t_minus_1, surv_T)
            hazard_at_event = disease_hazard_rates[batch_indices, event_times_disease]

            event_mask = event_indicators_disease == 1
            censored_mask = event_indicators_disease == 0

            log_likelihood = torch.zeros(batch_size, device=device)
            if event_mask.any():
                log_likelihood[event_mask] = (
                    torch.log(hazard_at_event[event_mask] + eps)
                    + torch.log(survival_at_event[event_mask] + eps)
                )
            if censored_mask.any():
                log_likelihood[censored_mask] = torch.log(survival_at_event[censored_mask] + eps)

            total_loss += -log_likelihood.mean()

        return total_loss / num_diseases


class FocalLoss_NotLogits_Multihead_Updated(nn.Module):
    """Focal BCE loss for probability outputs with optional isolated-outcome weighting and PCGrad."""

    def __init__(
        self,
        gamma=2.0,
        prioritize_isolated_outcomes=True,
        omega=1.0,
        omegas=None,
        use_pc_grad=False,
        isolated_per_timepoint=False,
    ):
        super().__init__()
        self.gamma = gamma
        self.prioritize_isolated_outcomes = prioritize_isolated_outcomes
        self.omega = omega
        self.omegas = list(omegas) if omegas is not None else [1.0] * 36
        self.use_pc_grad = use_pc_grad
        self.isolated_per_timepoint = isolated_per_timepoint

    def forward(self, y_hat, y_seq, y_mask):
        y_seq = y_seq.float()
        if self.isolated_per_timepoint:
            positive_counts = y_seq.sum(dim=1)
        else:
            positive_counts = y_seq.sum(dim=(1, 2))

        disease_losses = [] if self.use_pc_grad else None
        total_loss = 0.0

        for d in range(y_hat.size(1)):
            p = y_hat[:, d, :].clamp(1e-7, 1.0 - 1e-7)
            y = y_seq[:, d, :]
            m = y_mask[:, d, :]
            y = torch.where(m > 0, y, torch.zeros_like(y))

            bce = F.binary_cross_entropy(p, y, reduction="none")
            p_t = p * y + (1 - p) * (1 - y)
            loss = bce * ((1 - p_t) ** self.gamma)

            weight = torch.ones_like(loss)
            if self.prioritize_isolated_outcomes:
                if self.isolated_per_timepoint:
                    isolated = (positive_counts == 1) & (y == 1)
                else:
                    isolated = (positive_counts == 1).unsqueeze(-1) & (y == 1)
                omega_d = self.omegas[d] if d < len(self.omegas) else self.omega
                weight[isolated] += omega_d

            normalizer = torch.sum(weight * m) + 1e-8
            disease_loss = torch.sum(loss * weight * m) / normalizer

            if self.use_pc_grad:
                disease_losses.append(disease_loss)
            else:
                total_loss += disease_loss

        if self.use_pc_grad:
            return disease_losses
        return total_loss / y_hat.size(1)


class FocalLoss_NotLogits_Multihead_for_PC_Grad(nn.Module):
    """Per-disease focal BCE returning a list of per-head losses for PCGrad."""

    def __init__(self, gamma=2.0, prioritize_isolated_outcomes=True, omega=1.0, omegas=None):
        super().__init__()
        self.gamma = gamma
        self.prioritize_isolated_outcomes = prioritize_isolated_outcomes
        self.omega = omega
        self.omegas = list(omegas) if omegas is not None else [1.0] * 36

    def forward(self, y_hat, y_seq, y_mask):
        y_seq = y_seq.float()
        positive_counts = y_seq.sum(dim=1) if self.prioritize_isolated_outcomes else None
        total_loss = []

        for disease_idx in range(y_hat.size(1)):
            p = y_hat[:, disease_idx, :].clamp(1e-7, 1.0 - 1e-7)
            y = y_seq[:, disease_idx, :]
            m = y_mask[:, disease_idx, :]
            y = torch.where(m > 0, y, torch.zeros_like(y))

            bce_loss = F.binary_cross_entropy(p, y, reduction="none")
            p_t = p * y + (1 - p) * (1 - y)
            disease_loss = bce_loss * ((1 - p_t) ** self.gamma)

            weight = torch.ones_like(disease_loss)
            if self.prioritize_isolated_outcomes:
                isolated_mask = (positive_counts == 1) & (y == 1)
                omega_d = self.omegas[disease_idx] if disease_idx < len(self.omegas) else self.omega
                weight[isolated_mask] += omega_d
                disease_loss = disease_loss * weight

            normalizer = torch.sum(weight * m) + 1e-8
            total_loss.append(torch.sum(disease_loss * m) / normalizer)

        return total_loss


class FocalLoss_NotLogits_Multihead(nn.Module):
    """Focal BCE loss for probability outputs with disease-level isolated outcome weighting."""

    def __init__(self, gamma=2.0, prioritize_isolated_outcomes=True, omega=1.0, omegas=None):
        super().__init__()
        self.gamma = gamma
        self.prioritize_isolated_outcomes = prioritize_isolated_outcomes
        self.omega = omega
        self.omegas = list(omegas) if omegas is not None else [1.0] * 36

    def forward(self, y_hat, y_seq, y_mask):
        y_seq = y_seq.float()
        total_loss = 0.0
        positive_counts = y_seq.sum(dim=2).clamp(max=1).sum(dim=1)

        for d in range(y_hat.size(1)):
            p = y_hat[:, d, :].clamp(1e-7, 1.0 - 1e-7)
            y = y_seq[:, d, :]
            m = y_mask[:, d, :]
            y = torch.where(m > 0, y, torch.zeros_like(y))

            bce = F.binary_cross_entropy(p, y, reduction="none")
            p_t = p * y + (1 - p) * (1 - y)
            loss = bce * ((1 - p_t) ** self.gamma)

            weight = torch.ones_like(loss)
            if self.prioritize_isolated_outcomes:
                isolated = (positive_counts == 1).unsqueeze(-1) & (y == 1)
                omega_d = self.omegas[d] if d < len(self.omegas) else self.omega
                weight[isolated] += omega_d
                loss = loss * weight

            normalizer = torch.sum(weight * m) + 1e-8
            total_loss += torch.sum(loss * m) / normalizer

        return total_loss / y_hat.size(1)


class Paired_ECG_Shift_Loss(nn.Module):
    """Temporal consistency loss across longitudinal ECG pairs from the same patient."""

    def forward(self, y_hat, patient_ids, times):
        y_hat = y_hat.float()
        B, D, T = y_hat.shape
        device = y_hat.device

        time_diff_years = (times.unsqueeze(1) - times.unsqueeze(0)) / 365.25
        time_diff_bins = time_diff_years.round().long()
        same_patient = patient_ids.unsqueeze(1) == patient_ids.unsqueeze(0)
        valid_pairs = (time_diff_bins > 0) & same_patient & ~torch.eye(B, dtype=bool, device=device)

        if valid_pairs.sum() == 0:
            return y_hat.sum() * 0.0

        total_loss = y_hat.sum() * 0.0
        num_diseases = 0
        i_idx, j_idx = torch.where(valid_pairs)
        shifts = time_diff_bins[i_idx, j_idx]
        valid_t = torch.arange(T, device=device)

        for d in range(D):
            disease_preds = y_hat[:, d, :]
            pair_losses = []
            for k in range(len(i_idx)):
                shift = shifts[k]
                shifted_t = valid_t + shift
                mask = shifted_t < T
                if mask.any():
                    aligned_i = disease_preds[i_idx[k], shifted_t[mask]]
                    aligned_j = disease_preds[j_idx[k], mask]
                    pair_losses.append((aligned_i - aligned_j).pow(2).mean())

            if pair_losses:
                total_loss = total_loss + torch.stack(pair_losses).mean()
                num_diseases += 1

        return total_loss / max(num_diseases, 1)


class LikelihoodLoss_Multihead_Counterfactual(nn.Module):
    """Marked point process negative log-likelihood for counterfactual survival models."""

    def __init__(self, num_treatment_types):
        super().__init__()
        self.num_treatment_types = num_treatment_types

    def forward(self, lambda_out, outcome_out, treatment_out, outcomes, treatments, mask):
        device = lambda_out.device
        batch_size, num_diseases, max_followup = lambda_out.shape
        K = self.num_treatment_types
        total_loss = 0.0
        eps = 1e-8

        for disease_idx in range(num_diseases):
            lambda_rates = lambda_out[:, disease_idx, :]
            outcome_probs = outcome_out[:, disease_idx, :].clamp(eps, 1.0 - eps)
            treatment_probs = treatment_out[:, disease_idx, :, :].clamp(eps, 1.0 - eps)
            observed_mask = mask[:, disease_idx, :]
            y = outcomes[:, disease_idx, :]

            log_outcome_probs = y * torch.log(outcome_probs) + (1 - y) * torch.log(1 - outcome_probs)
            term1 = (log_outcome_probs * observed_mask).sum()

            log_treatment_probs = torch.zeros(batch_size, max_followup, device=device)
            for k in range(K):
                p_k = treatment_probs[:, k, :]
                a_k = treatments[:, k, :]
                log_treatment_probs += a_k * torch.log(p_k) + (1 - a_k) * torch.log(1 - p_k)

            term2 = ((torch.log(lambda_rates + eps) + log_treatment_probs) * observed_mask).sum()
            term3 = -(lambda_rates * observed_mask).sum()

            total_loss += -(term1 + term2 + term3) / batch_size

        return total_loss / num_diseases
