# Networks & Poverty: When Do Interventions Fail?

> **Research question**: Can we predict the persistence of poverty from **network structure**, especially when **Neo‑Classical Model (NCM)** assumptions are violated?

---

## TL;DR

We simulate wealth (token) exchanges on networks. First we test how **topology alone** shapes inequality (Phase 1). Then we **violate NCM assumptions** (Phase 2) and test whether inequality worsens—despite equal starting wealth and well‑intentioned transfers. Finally, we check **why individual interventions underperform** and what **network‑aware** strategies work (Phase 3).

---

## Theoretical Framework

* **Neo‑Classical Model (NCM) & Violations:** Frictionless exchange, perfect information, rational agents, no dissipation. Real systems break these—introducing frictions, bounded rationality, liquidity constraints, and path dependence.
* **Token Exchange Games (Naicker, 2019):** Agents = nodes, exchanges = weighted edges; closed vs open worlds; multilayer tokens; iterative update (x_{r+1} = W_r x_r + y_r). Metrics: entropy, velocity, fungibility.

> **Project thesis:** *Network structure + NCM violations* → **endogenous inequity** that persists even with benevolent policy.

**References (local):**

* `/theory/poverty_trap_definition_and_review_neo_classical_model_violations.pdf`
* `/theory/token_exchange_game_arxiv.pdf`

---

## Prior Findings (baseline, closed-world, single token)

From earlier experiments (equal initial wealth):

* **Degree vs. Gini** varies by topology

  * Scale‑free shows a broad wedge (higher inequality at many degrees)
  * Small‑world and ER random lean toward **lower Gini** at comparable average degree
* **Convergence over rounds**

  * Small‑world converges to **lowest Gini**; ER moderate; scale‑free **highest** steady‑state Gini

<p align="center">
  <img src="/results/figures/degree_vs_gini_by_topology.png" alt="Scatter of node degree vs Gini by topology" width="85%"/>
</p>

<p align="center">
  <img src="/results/figures/gini_over_time_by_topology.png" alt="Gini over rounds by topology with IQR bands" width="55%"/>
</p>

> **Takeaway:** Topology alone matters; scale‑free structures tend to be more unequal in this baseline.

---

## Roadmap & Milestones

### Phase 1 — *Life’s Not Fair* (Topology only)

* Replicate baseline across: ER, Watts–Strogatz, Barabási–Albert, lattice
* Metrics: Gini, entropy, inequality Lorenz plots, token velocity
* Output: comparison table + figure set

### Phase 2 — *Life’s Even Less Fair* (Introduce violations)

Add one violation at a time and compare to Phase 1:

* **Friction:** transaction fee (\tau) saps tokens each exchange (open game via (y_r))
* **Information limits:** trade only within k‑hop neighborhood; mis‑priced exchange weights
* **Bounded rationality:** sticky saving/hoarding propensities; random shocks
* **Liquidity constraints:** minimum token threshold to trade

**Victory condition:** Same networks show **larger** inequality and/or **slower** convergence with violations than under NCM‑like assumptions.

### Phase 3 — *Why Individuals Fail* (Interventions)

* Individual subsidies vs. **network‑aware**: rewiring to hubs, triadic closure, group transfers, UBI with dissipation
* Hypothesis: Individual fixes underperform without **critical mass (e.g., 95% neighbor adoption)** or structural change.

---

## Methods (baseline)

* **State:** (x_r \in \mathbb{R}^n) tokens per agent
* **Dynamics (closed):** (x_{r+1}=W_r x_r) with left‑stochastic (W_r)
* **Initialization:** equal wealth; random weighted edges per topology
* **Metrics:**

  * Gini; entropy (H=-\sum p_i \log p_i); velocity (mean outflow per step)
  * Record distributions each round; store seeds for reproducibility

---

## Repository Layout

```
/theory/                           # PDFs + notes
/simulation/
  ├── phase1_baseline.ipynb        # topology-only experiments
  ├── phase2_violations.ipynb       # friction, info limits, etc.
  ├── phase3_interventions.ipynb    # policy experiments
  ├── metrics.py                    # gini, entropy, velocity, lorenz
  └── networks.py                   # graph generators & helpers
/results/
  ├── figures/
  └── tables/
/docs/
  ├── methodology_overview.md
  └── references.bib
```

## License

MIT
