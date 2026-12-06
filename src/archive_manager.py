"""
Intelligent Archive Manager
Neural-network-based predictive archive management with guided reinjection.
Replaces rule-based crowding distance with learned contribution scoring.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Optional


# ── Contribution Predictor Network ───────────────────────────────────────────

class ContributionNet(nn.Module):
    """
    Predicts how much a candidate solution would contribute to archive quality.
    Input  : [normalised objective vector (n_obj) + archive statistics (4)]
    Output : contribution score in [0, 1]
    """

    def __init__(self, n_obj: int):
        super().__init__()
        input_dim = n_obj + 4  # objectives + [archive_size, mean_spread, min_dist, hv_estimate]
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)


# ── Archive Manager ───────────────────────────────────────────────────────────

class ArchiveManager:
    """
    Maintains an external archive of non-dominated solutions.
    Uses a neural network to score incoming solutions and
    a guided reinjection mechanism to escape stagnation.
    """

    def __init__(self,
                 n_obj: int,
                 max_size: int = 100,
                 stagnation_threshold: int = 20,
                 lr: float = 1e-3):

        self.n_obj               = n_obj
        self.max_size            = max_size
        self.stagnation_threshold= stagnation_threshold

        # Storage
        self.archive_X: list = []   # decision variables
        self.archive_F: list = []   # objective values

        # Stagnation tracking
        self._stagnation_counter = 0
        self._prev_archive_size  = 0
        self._prev_hv            = 0.0

        # Neural network scorer
        self.scorer    = ContributionNet(n_obj)
        self.optimizer = optim.Adam(self.scorer.parameters(), lr=lr)
        self.loss_fn   = nn.BCELoss()

        # Experience buffer for online training
        self._train_buffer: list = []

    # ── Non-Domination ────────────────────────────────────────────────────────

    @staticmethod
    def dominates(a: np.ndarray, b: np.ndarray) -> bool:
        """Return True if solution a dominates solution b."""
        return bool(np.all(a <= b) and np.any(a < b))

    def _non_dominated(self, objectives: list) -> list:
        """Return indices of non-dominated solutions from a list."""
        n   = len(objectives)
        nd  = []
        for i in range(n):
            dominated = False
            for j in range(n):
                if i != j and self.dominates(objectives[j], objectives[i]):
                    dominated = True
                    break
            if not dominated:
                nd.append(i)
        return nd

    # ── Archive Statistics ────────────────────────────────────────────────────

    def _archive_stats(self) -> np.ndarray:
        """Compute 4 summary statistics of the current archive."""
        if len(self.archive_F) == 0:
            return np.zeros(4, dtype=np.float32)

        F = np.array(self.archive_F)

        # Archive size (normalised)
        size_norm = len(self.archive_F) / self.max_size

        # Mean spread (average range per objective)
        spread = np.mean(F.max(axis=0) - F.min(axis=0) + 1e-8)
        spread_norm = np.clip(spread, 0, 1)

        # Min inter-solution distance
        if len(F) > 1:
            diffs = F[:, None, :] - F[None, :, :]
            dists = np.sqrt((diffs ** 2).sum(axis=-1))
            np.fill_diagonal(dists, np.inf)
            min_dist = dists.min()
        else:
            min_dist = 0.0
        min_dist_norm = np.clip(min_dist, 0, 1)

        # HV estimate (rough)
        ref       = F.max(axis=0) * 1.1 + 1e-8
        hv_est    = np.prod(np.clip(ref - F.min(axis=0), 0, None)) / (np.prod(ref) + 1e-8)
        hv_est    = float(np.clip(hv_est, 0, 1))

        return np.array([size_norm, spread_norm, min_dist_norm, hv_est], dtype=np.float32)

    # ── Contribution Score ────────────────────────────────────────────────────

    def _score_candidate(self, f: np.ndarray) -> float:
        """Predict contribution score using neural network."""
        stats   = self._archive_stats()
        f_norm  = np.clip(f, 0, None) / (np.abs(f).max() + 1e-8)
        inp     = np.concatenate([f_norm.astype(np.float32), stats])
        tensor  = torch.FloatTensor(inp).unsqueeze(0)
        with torch.no_grad():
            score = float(self.scorer(tensor).item())
        return score

    def _train_scorer(self, f: np.ndarray, label: float):
        """Online training step for the contribution predictor."""
        stats  = self._archive_stats()
        f_norm = np.clip(f, 0, None) / (np.abs(f).max() + 1e-8)
        inp    = np.concatenate([f_norm.astype(np.float32), stats])
        self._train_buffer.append((inp, label))

        if len(self._train_buffer) >= 16:
            batch_inp = torch.FloatTensor([b[0] for b in self._train_buffer])
            batch_lbl = torch.FloatTensor([[b[1]] for b in self._train_buffer])
            pred  = self.scorer(batch_inp)
            loss  = self.loss_fn(pred, batch_lbl)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self._train_buffer.clear()

    # ── Update Archive ────────────────────────────────────────────────────────

    def update(self,
               new_X: np.ndarray,
               new_F: np.ndarray) -> int:
        """
        Add batch of new solutions to the archive.
        Returns number of solutions added.
        """
        added = 0

        for x, f in zip(new_X, new_F):
            # Step 1: Check if f is dominated by any archive member
            dominated_by_archive = any(
                self.dominates(af, f) for af in self.archive_F
            )
            if dominated_by_archive:
                self._train_scorer(f, 0.0)
                continue

            # Step 2: Remove archive members dominated by f
            keep_idx = [
                i for i, af in enumerate(self.archive_F)
                if not self.dominates(f, af)
            ]
            self.archive_X = [self.archive_X[i] for i in keep_idx]
            self.archive_F = [self.archive_F[i] for i in keep_idx]

            # Step 3: Get contribution score
            score = self._score_candidate(f)

            # Step 4: Add if space available or score warrants replacement
            if len(self.archive_F) < self.max_size:
                self.archive_X.append(x.copy())
                self.archive_F.append(f.copy())
                self._train_scorer(f, 1.0)
                added += 1
            elif score > 0.5:
                # Replace the worst-scored existing member
                scores = [self._score_candidate(af) for af in self.archive_F]
                worst  = int(np.argmin(scores))
                self.archive_X[worst] = x.copy()
                self.archive_F[worst] = f.copy()
                self._train_scorer(f, 1.0)
                added += 1
            else:
                self._train_scorer(f, 0.0)

        # Update stagnation counter
        if len(self.archive_F) == self._prev_archive_size:
            self._stagnation_counter += 1
        else:
            self._stagnation_counter = 0
        self._prev_archive_size = len(self.archive_F)

        return added

    # ── Leader Selection ──────────────────────────────────────────────────────

    def select_leader(self) -> Optional[np.ndarray]:
        """Select a leader from the archive using tournament selection."""
        if len(self.archive_X) == 0:
            return None
        if len(self.archive_X) == 1:
            return self.archive_X[0].copy()

        # Pick 3 candidates, choose highest scored
        idxs      = np.random.choice(len(self.archive_X),
                                     size=min(3, len(self.archive_X)),
                                     replace=False)
        scores    = [self._score_candidate(self.archive_F[i]) for i in idxs]
        best_idx  = idxs[int(np.argmax(scores))]
        return self.archive_X[best_idx].copy()

    # ── Guided Reinjection ────────────────────────────────────────────────────

    def is_stagnating(self) -> bool:
        return self._stagnation_counter >= self.stagnation_threshold

    def get_reinjection_solutions(self, n: int = 5) -> Optional[np.ndarray]:
        """
        Return n archive solutions for reinjection when stagnation detected.
        Selects diverse solutions using max-min distance.
        """
        if len(self.archive_X) == 0:
            return None

        n         = min(n, len(self.archive_X))
        F         = np.array(self.archive_F)
        selected  = [0]

        for _ in range(n - 1):
            dists_to_selected = np.array([
                min(np.linalg.norm(F[i] - F[s]) for s in selected)
                for i in range(len(F))
                if i not in selected
            ])
            remaining = [i for i in range(len(F)) if i not in selected]
            if len(remaining) == 0:
                break
            next_idx  = remaining[int(np.argmax(dists_to_selected))]
            selected.append(next_idx)

        self._stagnation_counter = 0  # reset after reinjection
        return np.array([self.archive_X[i] for i in selected])

    @property
    def F(self) -> np.ndarray:
        if len(self.archive_F) == 0:
            return np.empty((0, self.n_obj))
        return np.array(self.archive_F)

    @property
    def X(self) -> np.ndarray:
        if len(self.archive_X) == 0:
            return np.empty((0,))
        return np.array(self.archive_X)

    def __len__(self):
        return len(self.archive_F)
