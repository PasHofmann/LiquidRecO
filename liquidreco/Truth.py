import numpy as np
from math import comb
from scipy.optimize import linear_sum_assignment

class HitTruth:
    """Truth information of one list of hits, same order as the hits.

    Per-hit scalars are numpy arrays. The segment fields are object arrays with one
    entry per hit, each entry holding one value per G4 segment of that hit (or None
    if the input file had no segment truth).
    """

    NO_PARTICLE = -1   # label for hits without any segment

    def __init__(self, n_segs, n_trajs, edep,
                 seg_starts=None, seg_stops=None, seg_edeps=None,
                 seg_lengths=None, seg_primary_ids=None, seg_contrib_ids=None):
        self.n_segs = np.asarray(n_segs, dtype=int)
        self.n_trajs = np.asarray(n_trajs, dtype=int)
        self.edep = np.asarray(edep, dtype=float)

        self.seg_starts = seg_starts            # per hit: [nSegs, 4]
        self.seg_stops = seg_stops              # per hit: [nSegs, 4]
        self.seg_edeps = seg_edeps              # per hit: [nSegs]
        self.seg_lengths = seg_lengths          # per hit: [nSegs]
        self.seg_primary_ids = seg_primary_ids  # per hit: [nSegs]
        self.seg_contrib_ids = seg_contrib_ids  # per hit: list of nSegs arrays

    def __add__(self, other):
        """Concatenate the hits of two HitTruth objects (e.g. x-fiber hits + y-fiber hits)."""
        def cat(a, b):
            if a is None or b is None:      # segment truth missing in one of them -> drop it
                return None
            return np.concatenate([a, b])

        return HitTruth(
            np.concatenate([self.n_segs, other.n_segs]),
            np.concatenate([self.n_trajs, other.n_trajs]),
            np.concatenate([self.edep, other.edep]),
            cat(self.seg_starts, other.seg_starts),
            cat(self.seg_stops, other.seg_stops),
            cat(self.seg_edeps, other.seg_edeps),
            cat(self.seg_lengths, other.seg_lengths),
            cat(self.seg_primary_ids, other.seg_primary_ids),
            cat(self.seg_contrib_ids, other.seg_contrib_ids),
        )

    def __len__(self):
        return len(self.edep)

    @property
    def has_segments(self):
        return self.seg_edeps is not None

    def select(self, mask):
        def sel(a):
            return None if a is None else a[mask]
        return HitTruth(
            self.n_segs[mask], self.n_trajs[mask], self.edep[mask],
            sel(self.seg_starts), sel(self.seg_stops), sel(self.seg_edeps),
            sel(self.seg_lengths), sel(self.seg_primary_ids), sel(self.seg_contrib_ids),
        )

    # ---------- derived quantities (replace the old "main track" fields) ----------
    def edep_by_primary(self):
        """Per hit: (primary_ids, edeps), energy summed over all segments of each primary."""
        assert self.has_segments, "no segment truth in this file"
        out = []
        for prim, edep in zip(self.seg_primary_ids, self.seg_edeps):
            if len(prim) == 0:
                out.append((np.empty(0, dtype=int), np.empty(0)))
                continue
            ids, inv = np.unique(prim, return_inverse=True)
            sums = np.zeros(len(ids))
            np.add.at(sums, inv, edep)
            out.append((ids, sums))
        return out

    @property
    def main_primary_id(self):
        """Primary with the most deposited energy in each hit (-1 if the hit has no segments).
        Equivalent to the old primary_id."""
        return np.array([
            ids[np.argmax(e)] if len(ids) else self.NO_PARTICLE
            for ids, e in self.edep_by_primary()
        ], dtype=int)

    @property
    def main_primary_fraction(self):
        """Fraction of the hit's energy that comes from its main primary."""
        return np.array([
            e.max() / e.sum() if len(e) and e.sum() > 0 else 0.0
            for _, e in self.edep_by_primary()
        ])

    def traj_ids_per_hit(self):
        """Per hit: unique ids of all trajectories that contributed to it (empty array if none)."""
        assert self.has_segments, "no segment truth in this file"
        out = []
        for contribs in self.seg_contrib_ids:
            ids = [np.asarray(c).ravel() for c in contribs if len(c) > 0]
            out.append(np.unique(np.concatenate(ids)) if ids else np.empty(0, dtype=int))
        return out





class ContingencyMatrix:
    """Rows = reco tracks (-1 = unassigned hits), columns = true particles."""
    UNASSIGNED = -1

    def __init__(self, r_ids, t_ids, M):
        self.r_ids = np.asarray(r_ids)
        self.t_ids = np.asarray(t_ids)
        self.M = np.asarray(M, dtype=float)

    @classmethod
    def from_labels(cls, reco_label, true_label, weight):
        r_ids, r = np.unique(reco_label, return_inverse=True)
        t_ids, t = np.unique(true_label, return_inverse=True)
        M = np.zeros((len(r_ids), len(t_ids)))
        np.add.at(M, (r, t), weight)
        return cls(r_ids, t_ids, M)

    @classmethod
    def from_hit_lists(cls, reco_label, traj_lists, split=True):
        """reco_label: [n_hits] track id per hit (-1 = unassigned).
        traj_lists: per hit, array of the true ids contributing to it.
        split=True: each hit has total weight 1, shared equally among its contributors.
        split=False: each hit counts fully for every contributor."""

        reco_entries = []    # one entry per (hit, contributing particle) pair
        true_entries = []
        weights = []

        for hit_index, contributors in enumerate(traj_lists):
            n_contributors = len(contributors)
            if n_contributors == 0:
                continue                      # hit without truth adds nothing

            if split:
                weight = 1.0 / n_contributors # hit weight 1, shared equally
            else:
                weight = 1.0                  # full weight for every contributor

            for true_id in contributors:
                reco_entries.append(reco_label[hit_index])
                true_entries.append(true_id)
                weights.append(weight)

        return cls.from_labels(np.array(reco_entries, dtype=int),
                            np.array(true_entries, dtype=int),
                            np.array(weights, dtype=float))

    def __add__(self, other):
        """Sum two matrices of the SAME event (e.g. zy + xz), aligned on the union of ids."""
        r_all = np.union1d(self.r_ids, other.r_ids)
        t_all = np.union1d(self.t_ids, other.t_ids)
        M = np.zeros((len(r_all), len(t_all)))
        for c in (self, other):
            rows = np.searchsorted(r_all, c.r_ids)
            cols = np.searchsorted(t_all, c.t_ids)
            M[np.ix_(rows, cols)] += c.M
        return ContingencyMatrix(r_all, t_all, M)

    # ---------- views ----------
    def total(self):
        return self.M.sum()

    def _real(self):
        """Matrix without the unassigned row, and the ids of the remaining rows."""
        keep = self.r_ids != self.UNASSIGNED
        return self.M[keep], self.r_ids[keep]

    def normalized(self, how="total"):
        if how == "total":
            return self.M / max(self.total(), 1e-12)
        if how == "column":    # per true particle: where did its weight go
            return self.M / np.maximum(self.M.sum(axis=0, keepdims=True), 1e-12)
        if how == "row":       # per reco track: what is it made of
            return self.M / np.maximum(self.M.sum(axis=1, keepdims=True), 1e-12)
        raise ValueError(how)

    # ---------- metrics ----------
    def purity(self):
        """Per reco track: largest share of a single particle. Returns {reco_id: purity}."""
        Mr, ids = self._real()
        return {int(i): row.max() / row.sum() for i, row in zip(ids, Mr) if row.sum() > 0}

    def completeness(self):
        """Per true particle: share of its weight in its best reco track (unassigned counts as lost)."""
        Mr, _ = self._real()
        col_tot = self.M.sum(axis=0)
        best = Mr.max(axis=0) if len(Mr) else np.zeros(len(self.t_ids))
        return {int(t): b / c for t, b, c in zip(self.t_ids, best, col_tot) if c > 0}

    def match(self, min_purity=0.5, min_completeness=0.5):
        """Many-to-one matching: several reco tracks may match the same true particle,
        but each reco track matches at most one. Returns [(reco_id, true_id), ...]
        (true ids can repeat).

        1. each reco track points to the true particle that dominates it, and needs purity >= min_purity
        2. the reco tracks pointing to the same particle are accepted only if together they
           contain >= min_completeness of that particle's weight
        """
        Mr, ids = self._real()
        if Mr.size == 0:
            return []
        col_tot = self.M.sum(axis=0)
        row_tot = Mr.sum(axis=1)

        # step 1: dominant true particle of each reco track
        best_col = Mr.argmax(axis=1)
        candidates = {}                       # column index -> list of row indices
        for i, j in enumerate(best_col):
            if row_tot[i] > 0 and Mr[i, j] / row_tot[i] >= min_purity:
                candidates.setdefault(j, []).append(i)

        # step 2: completeness of the particle, summed over all its reco tracks
        matches = []
        for j, rows in candidates.items():
            if Mr[rows, j].sum() / col_tot[j] >= min_completeness:
                matches.extend((int(ids[i]), int(self.t_ids[j])) for i in rows)
        return matches
    
    
    def pair_precision_recall(self):
        """Needs a matrix of hit COUNTS (build it with weight = ones)."""
        both = sum(comb(int(x), 2) for x in self.M.ravel())
        reco = sum(comb(int(x), 2) for x in self.M.sum(axis=1))
        true = sum(comb(int(x), 2) for x in self.M.sum(axis=0))
        return both / max(reco, 1), both / max(true, 1)

    def counts(self, **match_kwargs):
        """Raw numbers that can be summed over events. Ratios are computed at the very end."""
        Mr, ids = self._real()
        matches = self.match(**match_kwargs)
        rows = {int(r): k for k, r in enumerate(ids)}
        cols = {int(t): k for k, t in enumerate(self.t_ids)}
        correct = sum(Mr[rows[r], cols[t]] for r, t in matches)
        return {
            "n_true": len(self.t_ids), #number of true particles
            "n_reco": len(ids), #number of reconstructed tracks
            "n_true_matched": len({t for _, t in matches}),   # true particles that were found
            "n_reco_matched": len(matches),                   # reco tracks that belong to a true particle
            "hits_correct": correct, #sum over the shared energy of the pairs
            "hits_total": self.total(), #total shared energy
            "hits_unassigned": self.M[self.r_ids == self.UNASSIGNED].sum(), #energy that is not assigned to any track
        }

    def counts_by_type(self, pdg_of, group=lambda pdg: abs(int(pdg)), **match_kwargs):
        """Like counts(), but split by the type of the true particle.
        pdg_of: dict {true_id: pdg}. group: maps a pdg to the category key (here |pdg|, so e+ and e- are together)."""
        Mr, ids = self._real()
        rows = {int(r): k for k, r in enumerate(ids)}
        cols = {int(t): k for k, t in enumerate(self.t_ids)}
        matched_true = {}
        for r, t in self.match(**match_kwargs):
            matched_true.setdefault(t, []).append(r)
        col_tot = self.M.sum(axis=0)

        out = {}
        for t, k in cols.items():
            key = group(pdg_of[t])
            d = out.setdefault(key, {"n_true": 0, "n_matched": 0,
                                     "hits_total": 0.0, "hits_correct": 0.0})
            d["n_true"] += 1
            d["hits_total"] += col_tot[k]
            if t in matched_true:
                d["n_matched"] += 1
                d["hits_correct"] += sum(Mr[rows[r], k] for r in matched_true[t])
        return out
