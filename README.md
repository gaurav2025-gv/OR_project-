# Operations Research Project: OR_B_016
## Design a Robust (Min-Max) Inventory Policy for Critical Medical Supplies Under Demand Surges
### Validated with Real COVID-19 PPE Hospital Data (from `googledoc.png`)

---

### Project & Student Team Information
- **Project Code**: `OR_B_016`
- **Course**: Operations Research (OR)
- **Topic**: Design a robust (min-max) inventory policy for critical medical supplies, considering demand surges. Validate with COVID-19 PPE demand data.
- **Team Members**:
  1. **Gaurav Singh** (Roll No: `20253102`)
  2. **Gaurav Verma** (Roll No: `20253103`)
  3. **Gayakvad Shrey Hemalkumar** (Roll No: `20253104`)
  4. **Goripati Manish** (Roll No: `20253105`)

---

## 1. Classroom Syllabus Mathematical Framework

This project is formulated strictly using the core topics taught in our Operations Research coursework:

```
                            OPERATIONS RESEARCH MODULES
                                        │
        ┌───────────────────────────────┼───────────────────────────────┐
        ▼                               ▼                               ▼
   MODULE 1                        MODULE 2                        MODULE 3
Game Theory Minimax          Non-Linear Programming           Transportation Model
(Uncertainty & Oddments)      (Hessian & KKT Optim)            (VAM Penalty Method)
```

### Module 1: Game Theory & Minimax Principle (Decision Making Under Uncertainty)
- **Context**: In an uncertainty situation (COVID-19 pandemic), demand variation cannot be modeled with stationary probability distributions. We model the inventory problem as a two-player game against nature:
  - **Player A (Hospital Manager)**: Chooses stockpile strategy $S_1, S_2, S_3, S_4$.
  - **Player B (Nature / Demand Surges)**: Realizes demand states $D_1, D_2, D_3, D_4$.
- **Payoff / Cost Matrix $a_{ij}$**:
  $$a_{ij} = c \cdot S_i + h \cdot \max(0, S_i - D_j) + p \cdot \max(0, D_j - S_i)$$
  where $c = \$1.50$ (unit cost), $h = \$0.05$ (holding cost), $p = \$25.00$ (stockout penalty).
- **Minimax Principle**:
  $$\text{Minimax Strategy } S^* = \arg\min_i \left( \max_j a_{ij} \right)$$
  Minimizes the maximum losses / worst-case surge costs.
- **Saddle Point Condition**:
  $$\text{Maximin} = \max_i (\min_j a_{ij}), \quad \text{Minimax} = \min_j (\max_i a_{ij})$$
  If $\text{Maximin} == \text{Minimax}$, pure strategy saddle point exists.
- **Dominance Property**:
  In a cost matrix, row $X$ is dominated by row $Y$ if row $X \ge \text{row } Y$ (higher cost is deleted).
- **Mixed Strategy (Oddments Method for $2 \times 2$ Games)**:
  For reduced submatrix $\begin{pmatrix} a & b \\ c & d \end{pmatrix}$:
  $$P_1 = \frac{|c-d|}{|a-b| + |c-d|}, \quad P_2 = \frac{|a-b|}{|a-b| + |c-d|}$$
  $$q_1 = \frac{|b-d|}{|a-c| + |b-d|}, \quad q_2 = \frac{|a-c|}{|a-c| + |b-d|}$$
  $$\text{Value of Game } V = \frac{a|c-d| + c|a-b|}{|a-b| + |c-d|}$$

---

### Module 2: Non-Linear Programming & Karush-Kuhn-Tucker (KKT) Conditions
- **Hessian Matrix Minor Test (Convexity)**:
  $$f''(x) = (h + p) \cdot g(x) = 25.05 > 0 \implies D_1 > 0$$
  Since the principal minor $D_1 > 0$, the Hessian is **Positive Definite**, proving the cost function is **Strictly Convex** and guarantees a unique **Global Minimum**.
- **KKT Formulation Under Budget Constraint**:
  $$\min f(x) \quad \text{s.t. } g(x) = c x - B \le 0, \quad x \ge 0$$
  Lagrangian:
  $$L(x, \lambda) = f(x) + \lambda(c x - B)$$
  KKT Conditions:
  1. $\frac{\partial L}{\partial x} = f'(x) + \lambda c = 0$
  2. $\lambda(c x - B) = 0$
  3. $\lambda \ge 0, \quad c x \le B, \quad x \ge 0$
  - Case 1: $\lambda = 0$ (Unconstrained optimum: Critical Fractile $F(x^*) = \frac{p-c}{p+h} = 0.9381$).
  - Case 2: $\lambda > 0$ (Binding budget: $x^* = B / c$).

---

### Module 3: Transportation Distribution via Vogel's Approximation Method (VAM)
- Allocates supplies from Central Depots to Regional Hospital Clusters.
- Computes row and column penalties (difference between first minimum and second minimum cost).
- Allocates to the lowest cost cell in the maximum penalty row/column to obtain the initial basic feasible solution.

---

## 2. Real COVID-19 PPE Hospital Data (from `googledoc.png`)

Extracted from real crowdsourced data reported by frontline physicians during COVID-19:
- `covid_ppe_hospital_survey.csv` contains protocols from New York, SF Bay Area, Toronto, Panama, St. Louis, etc.
- **Demand Surge States**:
  - $D_1$ (Baseline Average Patient): $355$ N95 masks/day
  - $D_2$ (Suspected COVID Inflow): $888$ N95 masks/day
  - $D_3$ (Confirmed COVID Wave Peak): $2,132$ N95 masks/day
  - $D_4$ (Aerosolizing / ICU Emergency): $4,442$ N95 masks/day

---

## 3. Results Summary Table

| Strategy | Inventory Level ($S_i$) | Worst-Case Loss | Minimax Outcome | Recommendation |
| :--- | :---: | :---: | :---: | :---: |
| $S_1$ (Lean Baseline) | $355$ units | \$102,707.50 | Max loss too high | Catastrophic stockout risk |
| $S_2$ (Buffer Stock) | $1,244$ units | \$81,816.00 | Partial protection | Vulnerable to wave surge |
| $S_3$ (Wave Peak) | $2,132$ units | \$60,948.00 | High coverage | Sub-optimal in ICU peaks |
| **$S_4$ (Robust Reserve)** | **$4,442$ units** | **\$6,867.35** | **Optimal Minimax!** | **Guaranteed worst-case cap** |

> **Mathematical Finding**: Strategy $S_4$ reduces the maximum worst-case loss from **\$102,707.50** down to **\$6,867.35** (over **93% loss reduction**), proving the power of the Minimax principle in crisis decision-making!

---

## 4. How to Run

### In Your Activated `.venv`:

1. **Run the Core Optimization Model**:
   ```bash
   python model.py
   ```

2. **Launch the Interactive Web Dashboard**:
   ```bash
   streamlit run app_streamlit.py
   ```
   *(Opens `http://localhost:8501` in your browser)*

---

## 5. Project Files

| File | What it does |
| :--- | :--- |
| `model.py` | All the maths: demand states, cost matrix, minimax, oddments, KKT, VAM. Run it for a printed report. |
| `app_streamlit.py` | The dashboard. It only displays results from `model.py` and has no maths of its own. |
| `covid_ppe_hospital_survey.csv` | Real hospital data, typed in from `googledoc.png`. |
| `requirements.txt` | Install with `pip install -r requirements.txt`. |
