# Frank–Wolfe Algorithms for ((L_0, L_1))-Smooth Functions

This repository contains the implementation accompanying the article *“Frank–Wolfe Algorithms for ((L_0, L_1))-Smooth Functions”*.
The project demonstrates numerical experiments for the following algorithms:

* **Classic FW** — the standard Frank–Wolfe algorithm with a step size based on ((L_0, L_1))-smoothness.
* **Adaptive Classic FW** — the standard Frank–Wolfe algorithm where the smoothness constant (L) is selected adaptively, following
  Aivazian, G. V., et al. *“Adaptive variant of the Frank–Wolfe algorithm for convex optimization problems.”* *Programming and Computer Software* 49(6), 493–504 (2023).
* **((L_0, L_1))-FW** — the proposed Frank–Wolfe algorithm with a step size derived from ((L_0, L_1))-smoothness.
* **Adaptive ((L_0, L_1))-FW** — the proposed Frank–Wolfe algorithm with a step size based on ((L_0, L_1))-smoothness, incorporating an adaptive parameter-tuning scheme. The parameters are updated sequentially.

All numerical experiment results can be viewed in `ipynb/ex_L0_L1_and_FW.ipynb`.
The `lib` directory contains the algorithm implementations and utility functions.

