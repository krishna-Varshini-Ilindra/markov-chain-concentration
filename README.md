# Markov Chain Concentration — Non-Reversible Extension

**Krishna Varshini Ilindra**  
Portland, Oregon | krishnailindra17@gmail.com

---

I put this together while reading Rao's 2019 paper on 
concentration inequalities for Markov chains. The paper 
proves that for a reversible chain with spectral gap gamma, 
the time average of a bounded function concentrates around 
its stationary mean with probability at most 
exp(-gamma * t * epsilon^2 / 2). 

What I kept wondering about was the reversibility assumption. 
His 2025 preprint mentions the non-reversible case is still 
open. So I started working on it computationally to see 
if the same bound might hold with the pseudo-spectral gap 
replacing the spectral gap.

---

## What is in this repository

**spectral_gap.py**

Computes spectral gaps for four graph families — path, cycle, 
complete graph, and hypercube — by building the transition 
matrices and computing eigenvalues. Verifies the theoretical 
formulas numerically and also computes the pseudo-spectral gap 
for the drifted cycle across different drift values.

The most interesting part is the bottom right plot — it shows 
the pseudo-spectral gap growing with drift strength, which 
suggests non-reversibility helps rather than hurts 
concentration.

**concentration_verification.py**

Runs 30,000 simulations of a drifted cycle walk (n=20 
vertices, 200 steps per run) and checks whether the 
concentration bound holds with the pseudo-spectral gap 
plugged in. I tested four drift values and four deviation 
thresholds — 16 combinations total. The bound held in 
every single case.

---

## The thing I found surprising

For a random walk on a cycle where you go clockwise with 
probability p instead of 0.5, the pseudo-spectral gap 
turns out to be (2p-1)^2 times larger than the spectral 
gap of the ordinary symmetric cycle. So the more drift 
you add, the better the concentration gets. I was not 
expecting that going in.

I am not sure the theoretical argument behind this is 
fully rigorous — that is something I am still working on.

---

## References I relied on

- Rao (2019) — A Hoeffding inequality for Markov chains
- Rao (2025) — Towards a Banach space Chernoff bound 
  (arXiv:2508.02955)
- Paulin (2015) — Concentration inequalities for Markov 
  chains by Marton couplings and spectral methods
- Levin and Peres (2017) — Markov chains and mixing times
