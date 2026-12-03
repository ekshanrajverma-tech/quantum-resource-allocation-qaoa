# Mathematical model

Group: Ekshan Raj Verma, Sahil Shroff, Arvind Balajee Anantha Krishnan

Service placement on a cluster is written as a constrained binary quadratic program. A penalty reformulation turns it into a Quadratic Unconstrained Binary Optimization (QUBO) model. The QUBO is the Hamiltonian minimized by QAOA.

## Sets and indices

| Symbol | Meaning |
| --- | --- |
| \(i, a, b \in \mathcal{I}\) | services, \(\lvert\mathcal{I}\rvert = n\) |
| \(j \in \mathcal{J}\) | servers, \(\lvert\mathcal{J}\rvert = k\) |
| \((a,b) \in \mathcal{L}\) | traffic links |
| \((a,b) \in \mathcal{A}\) | anti-affinity pairs that must not share a server |

## Data

| Symbol | Meaning |
| --- | --- |
| \(c_i, m_i > 0\) | CPU and memory demand of service \(i\) |
| \(C_j, M_j > 0\) | CPU and memory capacity of server \(j\) |
| \(p_j > 0\) | power price of server \(j\) per hosted service |
| \(g_{ij} \ge 0\) | migration penalty of placing service \(i\) on server \(j\) |
| \(t_{ab} > 0\) | traffic weight of link \((a,b)\), paid only if \(a\) and \(b\) are separated |

## Decision variables

\[
x_{ij} \in \{0,1\}
\qquad
i \in \mathcal{I},\ 
j \in \mathcal{J}.
\]

\(x_{ij} = 1\) if and only if service \(i\) is placed on server \(j\).

## Model

\[
\begin{align*}
\min_{x} \quad
&
\sum_{i \in \mathcal{I}} \sum_{j \in \mathcal{J}} (p_j + g_{ij})\, x_{ij}
+
\sum_{(a,b) \in \mathcal{L}} t_{ab}
\left(
1 - \sum_{j \in \mathcal{J}} x_{aj}\, x_{bj}
\right)
\\[1em]
\text{s.t.} \quad
&
\sum_{j \in \mathcal{J}} x_{ij} = 1
&& i \in \mathcal{I}
&& \text{(assignment)}
\\
&
\sum_{i \in \mathcal{I}} c_i x_{ij} \le C_j
&& j \in \mathcal{J}
&& \text{(CPU)}
\\
&
\sum_{i \in \mathcal{I}} m_i x_{ij} \le M_j
&& j \in \mathcal{J}
&& \text{(memory)}
\\
&
x_{aj} + x_{bj} \le 1
&& (a,b) \in \mathcal{A},\ j \in \mathcal{J}
&& \text{(anti-affinity)}
\\
&
x_{ij} \in \{0,1\}
&& i \in \mathcal{I},\ j \in \mathcal{J}.
\end{align*}
\]

The traffic term is quadratic. Services \(a\) and \(b\) share server \(j\) exactly when \(x_{aj} x_{bj} = 1\). Under the assignment equations that product equals 1 for at most one server, so the sum is 1 when the link stays on one server and 0 when the link is split.

Let \(\mathcal{F}\) be the set of \(x\) that satisfy the constraints, and let \(C(x)\) be the objective. A solution is

\[
x^{\star} \in \arg\min_{x \in \mathcal{F}} C(x),
\qquad
C^{\star} = C(x^{\star}).
\]

For any feasible \(x\), the approximation ratio is \(C(x) / C^{\star}\). The ratio equals 1 exactly when \(x\) is optimal.

## QUBO model

QAOA minimizes an unconstrained quadratic function. Each constraint is added to \(C(x)\) with a penalty \(P > 0\) large enough that breaking a constraint costs more than any legal saving in \(C\).

Assignment, for each service \(i\):

\[
P\left(\sum_{j \in \mathcal{J}} x_{ij} - 1\right)^{2}.
\]

An inequality \(\sum_i a_i x_{ij} \le R_j\) is written with a slack \(s_j \in \{0, 1, \ldots, R_j\}\):

\[
\sum_i a_i x_{ij} + s_j = R_j.
\]

The slack is binary. For a capacity \(R_j = 3\),

\[
s_j = s_{j0} + 2 s_{j1},
\qquad
s_{j0}, s_{j1} \in \{0,1\},
\]

and the penalty is

\[
P\left(\sum_i a_i x_{ij} + s_{j0} + 2 s_{j1} - R_j\right)^{2}.
\]

If the load already exceeds \(R_j\), no allowed slack cancels the residual, so the square stays positive. CPU and memory each contribute one such term.

Anti-affinity has the form \(x_{aj} + x_{bj} \le 1\). That pattern needs no slack bit. Its penalty is the product \(P\, x_{aj}\, x_{bj}\), which is 0 unless both services sit on server \(j\).

The QUBO objective is \(C(x)\) plus every penalty, in the original bits and the slack bits. For a binary variable, \(x^2 = x\), so the expanded penalties stay quadratic. Slack bits are not part of the placement. They are dropped after measurement, and the assignment bits are tested for membership in \(\mathcal{F}\).

On a trap instance, \(n = 3\) and \(k = 2\) give 6 assignment bits. Four capacity inequalities with slack in \(\{0,1,2,3\}\) give 8 slack bits. The QUBO has 14 binary variables.

## Ising model

The substitution \(x = (1 - Z)/2\) replaces each bit by a Pauli-\(Z\) operator. \(Z = +1\) corresponds to \(x = 0\), and \(Z = -1\) corresponds to \(x = 1\). Linear terms become single \(Z\) operators. Products \(x_u x_v\) become \(Z_u Z_v\) plus lower-order terms. Up to a constant that does not change the minimizer,

\[
H = \sum_u h_u Z_u + \sum_{u < v} J_{uv} Z_u Z_v.
\]

\(H\) is diagonal in the computational basis. The energy of a basis state is the QUBO value of that bitstring. Minimizing \(C\) over \(\mathcal{F}\) is the same problem as minimizing the energy of \(H\), once infeasible states have been removed by the penalties.

## QAOA model

Let \(N\) be the number of QUBO bits. Depth \(p\) uses angles \(\gamma, \beta \in \mathbb{R}^{p}\) and the operators

\[
B = \sum_{q=1}^{N} X_q,
\qquad
\lvert \psi(\gamma,\beta) \rangle
=
\prod_{\ell=1}^{p}
\left(
e^{-i\beta_{\ell} B}\, e^{-i\gamma_{\ell} H}
\right)
\lvert +\rangle^{\otimes N}.
\]

\(\lvert +\rangle^{\otimes N}\) is the uniform superposition of every bitstring. \(e^{-i\gamma H}\) applies a phase \(e^{-i\gamma E(z)}\) to basis state \(\lvert z\rangle\). \(e^{-i\beta B}\) is an \(X\)-rotation on every qubit.

The classical outer model is

\[
\min_{\gamma,\beta}\ 
E(\gamma,\beta)
=
\langle \psi(\gamma,\beta) \rvert H \lvert \psi(\gamma,\beta) \rangle.
\]

COBYLA minimizes \(E\). The trap family uses \(p = 2\), so there are 4 angles. The state at the best angles is measured. A sample \(z\) is kept only when its assignment bits \(x(z)\) lie in \(\mathcal{F}\). The returned solution is the feasible sample of lowest cost \(C\).

## Model instance

The scheduler trap at expensive-rack price 10 is the model with

\[
\begin{align*}
\mathcal{I} &= \{\text{batch}, \text{web}, \text{cache}\},
&
\mathcal{J} &= \{A, B\},
&
\mathcal{L} &= \{(\text{web}, \text{cache})\},
&
\mathcal{A} &= \emptyset,
\\
(c, m) &= (2,2),\ (2,1),\ (1,1),
&
(C_j, M_j) &= (3,3),
&
(p_A, p_B) &= (1, 10),
&
t_{\text{web},\text{cache}} &= 10,
&
g_{ij} &= 0.
\end{align*}
\]

Batch with web exceeds CPU capacity 3. The only feasible partition is \(\{\text{batch}\}\) against \(\{\text{web}, \text{cache}\}\).

| Placement | Rack A | Rack B | \(C(x)\) | Ratio |
| --- | --- | --- | --- | --- |
| \(x^{\star}\) | web, cache | batch | \(1+1+10 = 12\) | 1 |
| local minimum | batch | web, cache | \(1+10+10 = 21\) | \(21/12 = 1.75\) |

Both rows are feasible and both pay zero traffic, because the hot pair shares a rack. They differ in every coordinate, so a search that moves only one or two services cannot go from the second row to the first. The QAOA measurement returns the first row.
