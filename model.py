"""
OR_B_016 - Robust (min-max) inventory policy for PPE under COVID-19 demand surges
Team: Gaurav Singh, Gaurav Verma, Gayakvad Shrey Hemalkumar, Goripati Manish

One small function per idea from class:
  load_demand_states()  real hospital survey -> 4 possible daily demands (D1..D4)
  make_strategies()     the 4 stockpile sizes the hospital can choose (S1..S4)
  cost_matrix()         game theory: cost of every (stockpile, demand) pair
  minimax()             game theory: pick the stockpile with the smallest worst case
  oddments_2x2()        game theory: mixed strategy for a 2x2 game
  kkt_order_quantity()  non-linear programming: best order size under a budget
  vam()                 transportation: Vogel's Approximation Method

Run `python model.py` to print every result, or `streamlit run app_streamlit.py`
for the dashboard.
"""

import numpy as np
import pandas as pd

# Cost numbers (the dashboard lets you change them)
UNIT_COST = 1.50       # c: price of buying one mask ($)
HOLDING_COST = 0.05    # h: cost of each mask left unused ($)
SHORTAGE_COST = 25.00  # p: penalty for each mask we are short ($)
BUDGET = 10000.0       # B: money available for buying masks ($)

# Transportation example: 2 central depots -> 3 hospital clusters
SHIP_COST = [[2.0, 4.0, 5.0],
             [3.0, 1.0, 6.0]]      # $ per box, depot -> cluster
DEPOT_SUPPLY = [2500, 3500]
CLUSTER_DEMAND = [1800, 2200, 2000]


# ---------------------------------------------------------------- data
def load_demand_states(path="covid_ppe_hospital_survey.csv"):
    """Turn the real hospital survey into 4 possible daily N95 demands.

    demand = (average N95 masks used per patient per day) x (number of patients)
    """
    survey = pd.read_csv(path)
    masks_per_patient = survey["N95_Per_Patient_Day"].mean()
    patients = [200, 500, 1200, 2500]  # normal day, suspected inflow, wave peak, ICU emergency
    labels = ["D1 (Baseline Average Patient)", "D2 (Suspected COVID Inflow)",
              "D3 (Confirmed COVID Wave Peak)", "D4 (Aerosolizing / ICU Emergency)"]
    D = np.array([int(round(masks_per_patient * n)) for n in patients])
    return survey, D, labels


def make_strategies(D):
    """The hospital's 4 choices: stock for D1, halfway between D1 and D3, D3, or D4."""
    return np.array([D[0], int(round(0.5 * (D[0] + D[2]))), D[2], D[3]])


# ---------------------------------------------------------- game theory
def cost_matrix(S, D, c=UNIT_COST, h=HOLDING_COST, p=SHORTAGE_COST):
    """a[i][j] = cost of stocking S[i] masks when demand turns out to be D[j].

    cost = buy everything + holding cost on leftovers + penalty on shortage
    """
    S = np.asarray(S, dtype=float)[:, None]   # column: one row per strategy
    D = np.asarray(D, dtype=float)[None, :]   # row:    one column per demand state
    A = c * S + h * np.maximum(0, S - D) + p * np.maximum(0, D - S)
    return np.round(A, 2)


def minimax(A):
    """Minimax rule: find the worst case (row maximum) of each strategy, pick the smallest."""
    worst_case = A.max(axis=1)              # worst cost of each strategy
    best = int(worst_case.argmin())         # the robust strategy
    maximin = A.min(axis=1).max()           # largest of the row minima
    minimax_value = A.max(axis=0).min()     # smallest of the column maxima
    return {"worst_case": worst_case,
            "best": best,
            "best_cost": worst_case[best],  # guaranteed maximum loss
            "maximin": maximin,
            "minimax": minimax_value,
            "has_saddle_point": bool(maximin == minimax_value)}


def oddments_2x2(M):
    """Mixed strategy of the 2x2 game [[a, b], [c, d]] using the oddments method."""
    (a, b), (c, d) = M
    r1, r2 = abs(c - d), abs(a - b)         # row oddments: row 1 gets the gap of row 2, and vice versa
    k1, k2 = abs(b - d), abs(a - c)         # column oddments: column 1 gets the gap of column 2, and vice versa
    P1, P2 = (r1 / (r1 + r2), r2 / (r1 + r2)) if r1 + r2 else (0.5, 0.5)
    q1, q2 = (k1 / (k1 + k2), k2 / (k1 + k2)) if k1 + k2 else (0.5, 0.5)
    V = (a * r1 + c * r2) / (r1 + r2) if r1 + r2 else a   # value of the game
    return {"a": a, "b": b, "c": c, "d": d,
            "row_oddments": [r1, r2], "col_oddments": [k1, k2],
            "P1": round(P1, 4), "P2": round(P2, 4),
            "q1": round(q1, 4), "q2": round(q2, 4),
            "value_of_game": round(V, 2)}


# ------------------------------------------------- non-linear programming
def kkt_order_quantity(D, c, h, p, budget):
    """Best order size x when we may spend at most `budget`, i.e. c*x <= budget.

    Lagrangian: L(x, lam) = f(x) + lam * (c*x - budget). There are two KKT cases:
      Case 1: lam = 0  -> budget is big enough, use the unconstrained optimum
      Case 2: lam > 0  -> budget is binding, spend all of it: x = budget / c
    """
    D = np.sort(D)
    fractile = max(0.0, min(1.0, (p - c) / (p + h)))        # critical fractile
    x_free = D[min(int(fractile * len(D)), len(D) - 1)]     # best x ignoring the budget
    if c * x_free <= budget:
        x, lam = x_free, 0.0
        case = "Case 1: lambda = 0 (Budget constraint is inactive)"
    else:
        x = budget / c
        share_covered = np.mean(D <= x)                     # F(x): how often demand <= x
        lam = max(0.0, (p - (p + h) * share_covered - c) / c)
        case = "Case 2: lambda > 0 (Budget constraint is binding/active)"
    return {"critical_fractile": round(fractile, 4),
            "unconstrained_x": round(float(x_free), 1),
            "x": round(float(x), 1),
            "lambda": round(float(lam), 4),
            "case": case}


# ------------------------------------------------------- transportation
def vam(cost, supply, demand):
    """Vogel's Approximation Method: builds a good first shipping plan.

    Repeat until everything is shipped:
      1. penalty of a row/column = gap between its two cheapest costs
      2. take the row/column with the biggest penalty
      3. ship as much as possible on its cheapest cell
    """
    cost = np.array(cost, dtype=float)
    supply, demand = [float(s) for s in supply], [float(d) for d in demand]
    ship = np.zeros(cost.shape)
    rows, cols = list(range(len(supply))), list(range(len(demand)))   # rows/cols still open

    def penalty(costs):
        costs = sorted(costs)
        return costs[1] - costs[0] if len(costs) > 1 else costs[0]

    while rows and cols:
        options = [(penalty([cost[i, j] for j in cols]), "row", i) for i in rows]
        options += [(penalty([cost[i, j] for i in rows]), "col", j) for j in cols]
        _, kind, k = max(options, key=lambda option: option[0])
        if kind == "row":
            i, j = k, min(cols, key=lambda col: cost[k, col])
        else:
            i, j = min(rows, key=lambda row: cost[row, k]), k
        ship[i, j] = min(supply[i], demand[j])
        supply[i] -= ship[i, j]
        demand[j] -= ship[i, j]
        if supply[i] == 0:
            rows.remove(i)
        if demand[j] == 0:
            cols.remove(j)
    return ship, round(float((ship * cost).sum()), 2)


# ---------------------------------------------------------- print report
def main():
    c, h, p = UNIT_COST, HOLDING_COST, SHORTAGE_COST
    _, D, labels = load_demand_states()
    S = make_strategies(D)
    names = [f"S{i + 1} (Qty={q})" for i, q in enumerate(S)]
    print("Demand surge states (N95 masks/day):", dict(zip(labels, D.tolist())))

    # 1. Game theory: cost matrix and minimax
    A = cost_matrix(S, D, c, h, p)
    game = minimax(A)
    table = pd.DataFrame(A, index=names, columns=labels)
    table["Row Max (Worst-Case)"] = game["worst_case"]
    print("\n[1] GAME THEORY - cost matrix (rows = our stockpile S, columns = demand D)")
    print(table.to_string())
    print(f"Maximin = {game['maximin']}   Minimax = {game['minimax']}   "
          f"Saddle point: {game['has_saddle_point']}")
    print(f"ROBUST CHOICE: {names[game['best']]} -> guaranteed worst-case loss "
          f"${game['best_cost']:,.2f}")

    # 2. Oddments method on the 2x2 sub-game (S2, S3 against D2, D3)
    odd = oddments_2x2(A[1:3, 1:3])
    print("\n[2] ODDMENTS METHOD - 2x2 sub-game (S2, S3 against D2, D3)")
    print(A[1:3, 1:3])
    print(f"Hospital mixes P1 = {odd['P1']}, P2 = {odd['P2']}   |   "
          f"Nature mixes q1 = {odd['q1']}, q2 = {odd['q2']}")
    print(f"Value of the game V = ${odd['value_of_game']:,.2f}")

    # 3. Non-linear programming: KKT with a budget
    kkt = kkt_order_quantity(D, c, h, p, BUDGET)
    print(f"\n[3] KKT CONDITIONS - best order size with budget ${BUDGET:,.0f}")
    print(f"Hessian D1 = h + p = {h + p} > 0, so the cost is strictly convex (global minimum)")
    print(f"Critical fractile = {kkt['critical_fractile']}   "
          f"Unconstrained x = {kkt['unconstrained_x']:,}   Constrained x* = {kkt['x']:,}")
    print(f"Lagrange multiplier = {kkt['lambda']}   ({kkt['case']})")

    # 4. Transportation: Vogel's Approximation Method
    ship, total = vam(SHIP_COST, DEPOT_SUPPLY, CLUSTER_DEMAND)
    print("\n[4] TRANSPORTATION - Vogel's Approximation Method")
    print(ship)
    print(f"Total shipping cost = ${total:,.2f}")


if __name__ == "__main__":
    main()
