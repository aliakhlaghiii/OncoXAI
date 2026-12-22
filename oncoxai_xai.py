"""Explainable survival models for OncoXAI.

Three parts, each small enough to read in one sitting:

1. Cox helpers       The same ridge Cox model and scores as notebook 01.
2. PrototypeCox      Risk as a weighted average over a few real, typical patients.
3. counterfactual    A genetic algorithm that looks for the smallest change to a
                     patient that brings the predicted risk down to a target.

All explanations describe what a model does. They are not treatment effects.
"""

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
from sklearn.model_selection import StratifiedKFold

LANDMARK = 42
HORIZON = 3 * 365 - LANDMARK  # days left between day 42 and year 3
PENALTY = 0.1

LD1, LD2 = "MRI LD Baseline", "MRI LD 1-3dAC"
CLINICAL = ["age", "HR Pos", "Her2MostPos"]
SET_B = CLINICAL + [LD1]
SET_C = SET_B + ["delta_mm"]


# 1. Cox helpers ------------------------------------------------------------

def day42_cohort(table):
    """Patients with complete predictors who are still event-free at day 42."""
    data = table.copy()
    data["delta_mm"] = data[LD2] - data[LD1]
    data = data.dropna(subset=SET_C + ["RFS", "rfs_ind"])
    data = data[data.RFS > LANDMARK].copy()
    data["time"] = data.RFS - LANDMARK
    return data.reset_index(drop=True)


def _fit_ridge_cox(x, frame):
    table = x.assign(time=frame.time.to_numpy(), rfs_ind=frame.rfs_ind.to_numpy())
    return CoxPHFitter(penalizer=PENALTY).fit(table, "time", "rfs_ind")


class CoxModel:
    """Ridge Cox regression on the raw features."""

    def __init__(self, columns):
        self.columns = list(columns)

    def fit(self, frame):
        self.cox = _fit_ridge_cox(self._inputs(frame), frame)
        return self

    def _inputs(self, frame):
        return frame[self.columns].astype(float).reset_index(drop=True)

    def log_risk(self, frame):
        """Log hazard relative to the average training patient."""
        return self.cox.predict_log_partial_hazard(self._inputs(frame)).to_numpy()

    def risk(self, frame, horizon=HORIZON):
        """Predicted probability of an event within `horizon` days."""
        base = self.cox.baseline_cumulative_hazard_.iloc[:, 0]
        cumulative = np.interp(horizon, base.index.to_numpy(), base.to_numpy())
        return 1 - np.exp(-cumulative * np.exp(self.log_risk(frame)))

    def contributions(self, frame):
        """Split log_risk into one additive part per model input."""
        inputs = self._inputs(frame)
        centred = inputs - self.cox._norm_mean[inputs.columns]
        return centred * self.cox.params_[inputs.columns]


# 2. Prototype model --------------------------------------------------------

def k_medoids(distance, k):
    """Pick k rows that minimise the total distance to the nearest pick.

    Start greedily, then swap a pick for another row while that helps.
    The result has no random component.
    """
    picks = [int(distance.sum(axis=0).argmin())]
    while len(picks) < k:
        nearest = distance[:, picks].min(axis=1)
        cost = np.minimum(nearest[:, None], distance).sum(axis=0)
        cost[picks] = np.inf
        picks.append(int(cost.argmin()))

    best = distance[:, picks].min(axis=1).sum()
    improved = True
    while improved:
        improved = False
        for position in range(k):
            others = picks[:position] + picks[position + 1:]
            nearest = distance[:, others].min(axis=1) if others else np.inf
            cost = np.minimum(np.reshape(nearest, (-1, 1)), distance).sum(axis=0)
            candidate = int(cost.argmin())
            if cost[candidate] < best - 1e-9:
                picks[position], best, improved = candidate, cost[candidate], True
    return picks


class PrototypeCox(CoxModel):
    """Cox regression on how closely a patient resembles k typical patients.

    1. Standardise the features and pick k real patients with k-medoids.
    2. Give each prototype a similarity weight. A patient's weights sum to 1.
    3. Fit a ridge Cox model on the weights.

    The log hazard is then a weighted average of one learned value per prototype.
    Prototypes are chosen without looking at outcomes.
    """

    def __init__(self, columns, k=6):
        super().__init__(columns)
        self.k = k

    def fit(self, frame):
        x = frame[self.columns].astype(float)
        self.mean, self.sd = x.mean(), x.std()
        z = self._scale(frame)
        distance = np.linalg.norm(z[:, None] - z[None], axis=2)
        picks = k_medoids(distance, self.k)
        self.prototypes = frame.iloc[picks].reset_index(drop=True)
        self.centres = z[picks]
        # Bandwidth: the typical distance from a patient to the closest prototype.
        self.width = np.median(distance[:, picks].min(axis=1))
        return super().fit(frame)

    def _scale(self, frame):
        return ((frame[self.columns].astype(float) - self.mean) / self.sd).to_numpy()

    def _inputs(self, frame):
        distance = np.linalg.norm(self._scale(frame)[:, None] - self.centres[None], axis=2)
        score = -distance ** 2 / (2 * self.width ** 2)
        score = np.exp(score - score.max(axis=1, keepdims=True))
        weights = score / score.sum(axis=1, keepdims=True)
        return pd.DataFrame(weights, columns=[f"P{i + 1}" for i in range(self.k)])

    def similarity(self, frame):
        return self._inputs(frame)

    def prototype_table(self, frame):
        """Describe each prototype and the patients who resemble it most."""
        closest = self.similarity(frame).to_numpy().argmax(axis=1)
        table = self.prototypes[self.columns].copy()
        table.index = [f"P{i + 1}" for i in range(self.k)]
        table["patients"] = [int((closest == i).sum()) for i in range(self.k)]
        table["events"] = [int(frame.rfs_ind[closest == i].sum()) for i in range(self.k)]
        table["predicted_risk"] = self.risk(self.prototypes)
        return table


# Validation ----------------------------------------------------------------

def brier_ipcw(train, test, risks, horizon=HORIZON):
    """Brier score at the horizon, with censoring weights from the training fold."""
    censor = KaplanMeierFitter().fit(train.time, 1 - train.rfs_ind)
    t = test.time.to_numpy()
    cases = (t <= horizon) & test.rfs_ind.eq(1).to_numpy()
    controls = t > horizon
    g_event = np.asarray(censor.predict(t[cases] - 0.5)).reshape(-1)
    g_end = float(censor.predict(horizon))
    error = ((1 - risks[cases]) ** 2 / g_event).sum() + (risks[controls] ** 2).sum() / g_end
    return error / len(test)


def cross_validate(frame, models, repeats=5):
    """Repeated five-fold validation on the same splits as notebook 01.

    `models` maps a name to a function that returns an unfitted model.
    None stands for the reference that ignores all features (Kaplan-Meier).
    """
    rows = []
    for repeat in range(repeats):
        folds = StratifiedKFold(5, shuffle=True, random_state=42 + repeat)
        for fold, (tr, va) in enumerate(folds.split(frame, frame.rfs_ind)):
            train, test = frame.iloc[tr], frame.iloc[va]
            for name, make in models.items():
                if make is None:
                    km = KaplanMeierFitter().fit(train.time, train.rfs_ind)
                    score, risk = 0.5, np.full(len(test), 1 - km.predict(HORIZON))
                else:
                    model = make().fit(train)
                    score = concordance_index(test.time, -model.log_risk(test), test.rfs_ind)
                    risk = model.risk(test)
                rows.append([repeat, fold, name, score, brier_ipcw(train, test, risk)])
    return pd.DataFrame(rows, columns=["repeat", "fold", "model", "C", "Brier"])


# 3. Evolutionary counterfactuals ------------------------------------------

GENES = CLINICAL + [LD1, LD2]
BINARY = ["HR Pos", "Her2MostPos"]


class CounterfactualSearch:
    """Find a small change to one patient that lowers the predicted risk.

    A candidate is a full patient: age, HR, HER2 and the two MRI diameters. The
    early change is recomputed from the diameters, so it always stays consistent.
    A lower cost is better:

        cost = 100 * (risk still above the target)
             + total change, with each feature divided by its range in the cohort
             + 0.05 * number of features changed

    Features outside `free` never change. Values stay inside the cohort's range.
    """

    def __init__(self, model, frame, free=(LD1, LD2)):
        self.model = model
        self.free = np.array([gene in free for gene in GENES])
        self.low = frame[GENES].min().to_numpy(float)
        self.high = frame[GENES].max().to_numpy(float)

    def risk(self, genes):
        table = pd.DataFrame(np.atleast_2d(genes), columns=GENES)
        table["delta_mm"] = table[LD2] - table[LD1]
        return self.model.risk(table)

    def cost(self, genes, start, target):
        excess = np.clip(self.risk(genes) - target, 0, None)
        change = np.abs(genes - start) / (self.high - self.low)
        return 100 * excess + change.sum(axis=1) + 0.05 * (change > 0).sum(axis=1)

    def run(self, patient, target, size=100, generations=60, seed=0):
        """Return the best candidate found, and whether it reaches the target."""
        rng = np.random.default_rng(seed)
        start = patient[GENES].to_numpy(float)
        step = 0.15 * (self.high - self.low)

        def tidy(genes):
            genes = np.clip(np.round(genes), self.low, self.high)
            # Untouched features keep the patient's exact value.
            return np.where(self.free & (np.abs(genes - start) >= 0.5), genes, start)

        def mutate(genes):
            noise = rng.normal(0, step, genes.shape)
            flip = 1 - 2 * genes  # turns 0 into 1 and 1 into 0
            noise = np.where(np.isin(GENES, BINARY), flip, noise)
            return genes + noise * (rng.random(genes.shape) < 0.3)

        # Start from random patients inside the cohort's range, plus the patient.
        population = tidy(rng.uniform(self.low, self.high, (size, len(GENES))))
        population[0] = start
        cost = self.cost(population, start, target)
        for _ in range(generations):
            # Parents: the better of two random candidates (tournament).
            pairs = rng.integers(size, size=(2, 2, size))
            mum, dad = [np.where(cost[a] < cost[b], a, b) for a, b in pairs]
            # Crossover: each feature comes from one parent or the other.
            mix = rng.random(population.shape) < 0.5
            children = np.where(mix, population[mum], population[dad])
            # Mutation: change some features. A few go back to the patient's value.
            children = mutate(children)
            children = np.where(rng.random(children.shape) < 0.1, start, children)
            children = tidy(children)
            # Selection: keep the best of parents and children.
            population = np.vstack([population, children])
            cost = np.concatenate([cost, self.cost(children, start, target)])
            keep = np.argsort(cost, kind="stable")[:size]
            population, cost = population[keep], cost[keep]

        best = pd.Series(population[0], index=GENES)
        risk = float(self.risk(population[0])[0])
        return {"patient": best, "risk": risk, "reached": risk <= target,
                "cost": float(cost[0]), "changed": [g for g in GENES if best[g] != patient[g]]}

    def exhaustive(self, patient, target):
        """Check the search by trying every whole-millimetre pair of diameters."""
        start = patient[GENES].to_numpy(float)
        axes = [np.arange(np.ceil(self.low[i]), self.high[i] + 1) for i in (3, 4)]
        axes = [np.append(axis, start[i]) for axis, i in zip(axes, (3, 4))]
        first, second = [a.ravel() for a in np.meshgrid(*axes)]
        grid = np.tile(start, (len(first), 1))
        grid[:, 3], grid[:, 4] = first, second
        cost = self.cost(grid, start, target)
        best = cost.argmin()
        risk = float(self.risk(grid[best])[0])
        return {"patient": pd.Series(grid[best], index=GENES), "risk": risk,
                "reached": risk <= target, "cost": float(cost[best])}
