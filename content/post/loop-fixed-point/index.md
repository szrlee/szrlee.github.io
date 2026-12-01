---
title: "Move one edge, and the loop can become a solver"
subtitle: "Which position the fed-back state lands on, and what follows for the equations, decoding, training and the gradient"
summary: "The most basic difference between the classic loop transformer, Mixture-of-Loops, and the full-bandwidth transformer is a single choice: which position the fed-back state lands on. This note starts from that choice and works out their equations, decoding, training, and gradient, and how decoding can be made faster. The structural claims are checked numerically, and there is one toy experiment; the open problems are listed in Section 9."
authors:
  - admin
tags:
  - Looped Transformers
  - Latent Reasoning
  - Language Models
  - Training Dynamics
  - Speculative Decoding
categories:
  - Research
  - Theory
date: '2026-11-30T00:00:00Z'
lastmod: '2026-11-30T00:00:00Z'
math: true
draft: false

citation: |
  @online{li-2026-loop-fixed-point,
    title  = {Move one edge, and the loop can become a solver},
    author = {Li, Yingru},
    year   = {2026},
    month  = nov,
    url    = {https://richardli.xyz/post/loop-fixed-point/}
  }

sidebar:
  toc: true
---

中文版：[挪一条边，loop 就能变成求解器](/post/loop-fixed-point/zh/)

{{% callout note %}}
1. If the fed-back state lands on the **same position** (the classic loop), the equation is implicit and every token takes $R$ traversals. If it lands on a **later position** (the full-bandwidth transformer, MoLT-KV), the equation is explicit.
2. An explicit equation can be solved exactly in one traversal, so decoding goes back to one traversal per token and loops survive only where parallelism is needed (training, prompt prefill), as iterations of a solver. The price is a different function class: depth per token is traded for depth that accumulates along the sequence.
3. Its gradient is a finite series with one term per number of passes through feedback (hops); current training keeps at most the first three, and the one-hop term is already known to matter. How fast these terms decay sets, all at once, the bias of the truncated gradient, the convergence of parallel training, and the cost of parallel verification.
4. Speculative decoding, Medusa, EAGLE, DFlash and Jacobi decoding are one family: guess a block, then verify it in one parallel pass. Feedback models get stuck at verification: one pass confirms exactly one token. Coarsening the recurrence into blocks makes verification exact again, at the price of serial depth.
5. A toy experiment (small models, one synthetic task) supports three of these points: once the block is longer than what the layers inside it can handle, the coarsened model falls to chance; models trained with only two or three passes work as a deep recurrence; but with only two passes and an open gradient, extrapolation fails, and detaching or a third pass repairs it.
{{% /callout %}}

The most basic difference between the classic loop transformer, Mixture-of-Loops, and the full-bandwidth transformer is a single choice: which position the fed-back state lands on. This note starts from that choice and works out their equations, decoding, training, and gradient, and how decoding can be made faster. The structural claims are checked numerically, and there is one toy experiment; the open problems are listed in Section 9.

## 1. The narrow channel

An autoregressive transformer computes along two axes. Across the sequence, attention reads the KV of every earlier token. Through depth, each token passes through {{< math >}}$L${{< /math >}} layers. After each step the top-layer state is sampled down to one discrete token, and only that token re-enters at the bottom. The {{< math >}}$D${{< /math >}}-dimensional state is discarded, so each step has a serial depth of exactly {{< math >}}$L${{< /math >}}, and the only way to compute deeper is to write intermediate results out as tokens. (The two-axes framing is from the [FBT paper](https://arxiv.org/abs/2608.08888).)

To let a model compute longer before it commits to a token, state has to re-enter the stack. The first thing to decide is **which position** the fed-back state lands on.

## 2. Where the edge lands

Draw positions as columns and loops as rows. The fed-back state is an edge in that picture. Of the three approaches below, the first two differ in the direction of that edge, and the last two in whether the loops are run to the end.

{{< livefig "loop-edge" `**Figure 1. Where the edge lands, with <i>R</i> = 3.** Each circle is one computation of one position through the stack; columns are positions and rows are loops. Orange arrows are the fed-back state, thin grey arrows are reads of the prefix within a loop (details differ by model). (a) The orange edge is vertical, so every column has to be computed three times, bottom to top. (b) The orange edge becomes diagonal, so every node in a column needs only the states of the previous column and the three loops of a new token run together in one forward pass: latency drops, compute does not. (c) Conceptually, run the loops of (b) until nothing changes and each column is left with a single value; the loop axis disappears. Dashed arcs show that MoLT-KV can also read earlier positions directly.` 564 `Where the edge lands, with R = 3` >}}

**(a) On the same position.** The classic loop ([Universal Transformer](https://arxiv.org/abs/1807.03819), 2018 onward) applies a weight-shared stack {{< math >}}$R${{< /math >}} times at every position:

{{< math >}}
$$
h_t^{(r)} = G_\theta\big(h_t^{(r-1)},\; h_{\lt t}^{(r)}\big)
$$
{{< /math >}}

Effective depth is {{< math >}}$R \cdot L${{< /math >}} at the parameter count of {{< math >}}$L${{< /math >}} layers. Take {{< math >}}$r${{< /math >}} to infinity and, if the iteration converges, the limit satisfies {{< math >}}$h_t^* = G_\theta(h_t^*, h_{\lt t}^*)${{< /math >}}. The unknown {{< math >}}$h_t^*${{< /math >}} appears on the right-hand side, so this is an **implicit** equation. Every position needs its own inner iteration, and {{< math >}}$R${{< /math >}} is the number of iterations: each new token costs {{< math >}}$R${{< /math >}} traversals, and the KV of all {{< math >}}$R${{< /math >}} loops must be cached. The iteration does not terminate in finitely many steps, and training usually fixes {{< math >}}$R${{< /math >}} at a small value, so {{< math >}}$R${{< /math >}} is part of the model. ([Deep Equilibrium Models](https://arxiv.org/abs/1909.01377) take the other route and solve this implicit equation directly by root finding.)

**(b) Moved to the previous position.** [PLT](https://arxiv.org/abs/2510.24824) (2025) lets loop {{< math >}}$r${{< /math >}} at position {{< math >}}$t${{< /math >}} read the embedding plus the loop {{< math >}}$r-1${{< /math >}} state of the previous position, no longer its own. In general form,

{{< math >}}
$$
z_t^{(r)} = F_\theta\big(x_{\le t},\; z_{\lt t}^{(r-1)}\big)
$$
{{< /math >}}

Here {{< math >}}$z_t${{< /math >}} does not appear on the right. All {{< math >}}$R${{< /math >}} loops of a new token need only states the previous position has already computed, so they run together in one forward pass and latency is close to a model without loops. But compute is still {{< math >}}$R${{< /math >}} times, and {{< math >}}$R${{< /math >}} is still part of the model.

**(c) Then run the loops until nothing changes.** Once the edge has moved, the loops can be run until the state stops changing, and that result needs only one computation per position (next section). The equation is now **explicit** and the loop axis disappears. Three models from 2026 decode this way:

- **Full-bandwidth transformer** (FBT, August). The previous position's top-layer state is gated elementwise by the current token embedding and becomes the input: {{< math >}}$\tilde e_t = W^H h_{t-1}^{L} \odot \sigma(W^G e_t)${{< /math >}}.
- **MoLT-KV** ([Mixture-of-Loops Transformer](https://arxiv.org/abs/2611.34923), November). Every loop restarts from the embedding; the previous loop's final output is projected into memory KV, which every layer of strictly later positions reads.
- **LRT** ([Latent Recurrent Transformer](https://arxiv.org/abs/2605.26797), May). Injects the previous position's upper-middle-layer state into every layer.

<details class="spoiler">
<summary>Earlier work with the same structure, and an existing classification</summary>

The earlier [Feedback Transformer](https://arxiv.org/abs/2002.09402) (2020) has the same structure but can only be trained sequentially. The MoLT paper takes the same path internally: MoLT-R keeps the same-position residual and needs {{< math >}}$R${{< /math >}} traversals per token; MoLT-KV drops it and needs one.

A similar classification already exists. [Mozer et al.](https://arxiv.org/abs/2604.17121) (2026) file the classic loop under depth recurrence with many tokens per recurrence step, and give a separate cell to deep-to-shallow feedback with one token per step. This note's two classes correspond to those two cells; “implicit versus explicit” and “PLT as the bridge” are this note's wording. The PLT paper labels nodes by where a chain starts (row {{< math >}}$l${{< /math >}} at step {{< math >}}$i${{< /math >}} is called the {{< math >}}$l${{< /math >}}-th loop of token {{< math >}}$i-l+1${{< /math >}}); Figure 1 labels them by the step at which they are computed, and shows the same graph.

</details>

## 3. The explicit equation: one equation, two solvers

When the edge lands on a later position, run enough passes (at most the sequence length plus one) and the state stops changing. It then satisfies

{{< math >}}
$$
z_t^* = F_\theta\big(x_{\le t},\; z_{\lt t}^*\big), \qquad t = 1,\dots,n
$$
{{< /math >}}

where {{< math >}}$z_t${{< /math >}} is the state that position {{< math >}}$t${{< /math >}} feeds back: the final output in MoLT, the top-layer state in FBT. Unknown {{< math >}}$t${{< /math >}} depends only on the unknowns before it, so this is the nonlinear version of a lower-triangular system, and there are two ways to solve it:

- **Forward substitution** (decoding). Solve {{< math >}}$z_1^*${{< /math >}}, substitute to get {{< math >}}$z_2^*${{< /math >}}, and continue. Each position is computed once and the result is exact, but the order is sequential.
- **Jacobi iteration** (training). Start from an initial guess and update all positions in parallel on every sweep. The exact region advances by one position per sweep. In both models the initial guess is one forward pass without feedback; after that, each MoLT loop or FBT pass is one sweep.

{{< livefig "loop-solvers" `**Figure 2. One equation, two solvers (<i>n</i> = 8).** Each row of the Jacobi panel is one sweep. The exact region advances one cell per sweep and ends up filling a lower triangle; that is set by the structure and does not depend on the gain. The size of the remaining error does depend on the per-hop gain <i>a</i>: for <i>a</i> &lt; 1 it is small after a few sweeps, and for <i>a</i> &gt; 1 it keeps growing until the triangular structure cuts it off. This is the simplest toy system: each position reads only the previous one with gain <i>a</i>, and the initial guess is off by 1 at every position. Figure 5 in Section 6 is the backward version of the same system.` 364 `One equation, two solvers (n = 8)` >}}

### Three consequences

1. **Decoding is an exact solve.** Token-by-token decoding from an empty cache produces {{< math >}}$z^*${{< /math >}} itself, which is what the sweeps converge to once they stop changing. It is not the same computation as the one or two sweeps used in training. In practice the prompt is prefilled with one or two parallel passes, and that part is approximate.
2. **The loop count is the solver's iteration count**, not a property of the model. This is the basic difference from the classic loop and from PLT, where the {{< math >}}$R${{< /math >}} traversals are the model.
3. **Training only sees very early iterates.** MoLT trains with 2 loops, which is an initial guess plus one sweep. In FBT's main runs, 75% of batches contain only the initial pass and the rest add one or two sweeps. Training never directly sees the deeply recursive states that decoding produces.

<details class="spoiler">
<summary>Attribution: what each paper proves, and which names are this note’s</summary>

MoLT proves that the solution is unique and that position {{< math >}}$t${{< /math >}} stabilizes after finitely many loops with no contraction assumption (Appendix B.1, Proposition 1), and states that empty-cache single-traversal decoding reaches that solution (Section 3.5). FBT has no such proof and describes {{< math >}}$K${{< /math >}} passes as a finite-horizon approximation; for FBT, the claim that token-by-token decoding is exact follows from the same triangular structure. The name Jacobi has precedent: [PCCoT](https://arxiv.org/abs/2506.18582) (2025) uses Jacobi iteration to update latent thought tokens in parallel, and FBT speaks of “Jacobi-style refinement passes” when it discusses post-training. MoLT's own name is loop forcing: a loss on every loop, trained in parallel across positions. Calling the decoder forward substitution is this note's wording.

</details>

## 4. The function class changes

Moving the edge changes more than cost.

- **What it buys.** Decoding goes back to one traversal per token. Depth now accumulates along the sequence: the state at position {{< math >}}$t${{< /math >}} can depend on a chain of {{< math >}}$t${{< /math >}} states. The qualitative conclusion of Mozer et al. is that recurrence through depth cannot track state indefinitely, because propagation is still limited by depth, while deep-to-shallow feedback across positions can.
- **What it costs.** A position can no longer be refined in place. The first position only ever gets {{< math >}}$L${{< /math >}} layers, the model cannot think longer on a single token, and the classic loop's knob of running a few more loops is gone. It can be recovered by inserting thought tokens: each extra token adds one hop. A [follow-up by the LRT authors](https://arxiv.org/abs/2609.21605) measured that, in their setup, one thought token recovers about 89% of the gain from doubling depth on average.

How large the cost is can be read off MoLT's ablations. Adding back the same-position reads lowers validation CE by about 0.005, in single early-training runs, and the paper notes that those configurations cannot decode in a single traversal.

<details class="spoiler">
<summary>The ablation table</summary>

Validation CE of \~113M models after 3B training tokens, one seed.

| Model | Validation CE | Traversals per token |
|---|---|---|
| Single loop | 3.318 | 1 |
| Residual 2-loop (classic loop) | 3.299 | 2 |
| MoLT-R, best configuration | 3.284 | 2 |
| MoLT-KV, dense / sparse | 3.302 / 3.291 | 1 |
| U-MoLT | 3.279 | 1 |
| The two rows above, also reading the previous loop's KV at the same position | 3.297 / 3.286 / 3.273 | 2 |

In the table, dense means MoLT's attention replaces ordinary attention in every layer, and sparse means ordinary attention is kept in alternating layers. U-MoLT is MoLT's main variant: the first half is an encoder with loops, the second half is a decoder outside the feedback path, and the decoder reads the encoder's output through its own KV projections, so feedback is separated from reading out the prediction.

MoLT-R, which also keeps the residual, beats single-traversal MoLT-KV by 0.007 to 0.018, while U-MoLT overtakes it. These are single early-training runs, so read them as an order of magnitude.

</details>

### Two ways to read within the same class: FBT vs MoLT-KV

At the fixed point the two are the same kind of recurrence: over positions, one hop per token. They differ in how they read.

{{< livefig "loop-read" `**Figure 3. Two ways to read within the same class.** All three panels show the decoding of one new token (right column), and only the new token's reads are drawn. The dashed line is the sampled token. The standard model discards the top state. FBT sends it (orange) into the next position's input. MoLT-KV puts it into memory (green) for every layer of later positions to read.` 757 `Two ways to read within the same class` >}}

<details class="spoiler">
<summary>Side by side: what is fed back, where it enters, what it costs</summary>

|  | FBT | MoLT-KV |
|---|---|---|
| What is fed back | the previous position's top-layer state, one {{< math >}}$D${{< /math >}}-dimensional vector | the final outputs of all earlier positions |
| Where it enters | the bottom input only, as a product with a gate from the token embedding | every layer, read by attention through per-layer KV projections |
| Ordinary same-depth attention | kept | removed; across positions only final outputs are read |
| Processing left after the read | the full {{< math >}}$L${{< /math >}} layers | read at layer {{< math >}}$\ell${{< /math >}}, so {{< math >}}$L - \ell${{< /math >}} layers remain |
| Change to a standard model | two {{< math >}}$D \times D${{< /math >}} matrices; architecture, KV cache, and language-modeling objective unchanged | attention in every layer replaced by MoLA; the cache holds memory KV |
| Decoding overhead | under 1% in theory, about 2% slower as measured | one traversal, 1× KV cache; U-MoLT matches latency on \~113M models |
| Prompt prefill | one pass, or one more pass with feedback | one or two parallel loops |
| Training compute | 1.28× to 1.5× | about 2.01× (U-MoLT) |

</details>

<span class="claim-tag claim-tag--i">This note's analysis</span> The two papers do not compare against each other. What follows is read off the structure.

- FBT is a standard transformer plus one narrow, deep recurrent edge. Top-level information from farther back is only available indirectly: it first enters the next position's input and is then read by later positions through that position's KV.
- MoLT-KV is a wide, content-addressed memory: any layer can read any earlier position directly. But it gives up the horizontal path for shallow features. Across positions only final outputs can be read, and the final output also has to predict the next token.
- The two function sets look incomparable, which is not proved. MoLT's ablations offer circumstantial support: a variant that keeps ordinary attention in alternating layers beats the one that replaces all of it, and U-MoLT, the main variant, whose predictions are read out by a decoder outside the feedback path, does better still.

## 5. The gradient: the chain rule, grouped by hops

With decoding understood, turn to training. Call one pass through feedback a **hop**. Take a three-position relay: the input is bits {{< math >}}$x_1, x_2, x_3${{< /math >}} and the last position must output their parity. Position 1 stores {{< math >}}$x_1${{< /math >}}. Position 2 reads {{< math >}}$z_1${{< /math >}}, XORs it with {{< math >}}$x_2${{< /math >}}, and writes the result to {{< math >}}$z_2${{< /math >}}. Position 3 reads {{< math >}}$z_2${{< /math >}} and answers.

{{< math >}}
$$
\begin{aligned}
z_1 &= F_\theta(x_1) \\
z_2 &= F_\theta(x_2,\, z_1) \\
z_3 &= F_\theta(x_3,\, z_1,\, z_2)
\end{aligned}
$$
{{< /math >}}

Suppose only position 3 has a loss {{< math >}}$\mathcal{L}_3${{< /math >}}. Write {{< math >}}$u_3 = \partial\mathcal{L}_3/\partial z_3${{< /math >}} and {{< math >}}$J_{tj} = \partial F_t/\partial z_j${{< /math >}}. All three positions share {{< math >}}$\theta${{< /math >}}, so

{{< math >}}
$$
\begin{aligned}
\frac{d\mathcal{L}_3}{d\theta} = u_3^\top\Big[\, &\partial_\theta F_3 \\
&+ J_{32}\,\partial_\theta F_2 + J_{31}\,\partial_\theta F_1 \\
&+ J_{32}J_{21}\,\partial_\theta F_1 \,\Big]
\end{aligned}
$$
{{< /math >}}

{{< livefig "loop-hops" `**Figure 4. Paths from <i>θ</i> to ℒ<sub>3</sub>.** Each path from <i>θ</i> to ℒ<sub>3</sub> is one term of the gradient, and its hop count is the number of <i>z</i> → <i>z</i> edges it uses. The moving dots are the gradient, flowing from the loss back to <i>θ</i> against the arrows.` 645 `Paths from theta to the loss at position 3` >}}

### General form

Stack all positions into {{< math >}}$z^* = F(z^*, \theta)${{< /math >}} and differentiate:

{{< math >}}
$$
\frac{dz^*}{d\theta} = (I-J)^{-1}\,\frac{\partial F}{\partial\theta}
$$
{{< /math >}}

Because {{< math >}}$J_{tj} = 0${{< /math >}} for {{< math >}}$j \ge t${{< /math >}}, {{< math >}}$J${{< /math >}} is strictly lower-triangular and {{< math >}}$J^n = 0${{< /math >}}. So

{{< math >}}
$$
(I-J)^{-1} = \sum_{k=0}^{n-1} J^k
$$
{{< /math >}}

{{< math >}}
$$
\big(J^k\big)_{tj} = \sum_{j\lt i_1\lt \cdots\lt i_{k-1}\lt t} J_{t\,i_{k-1}}\cdots J_{i_1 j}
$$
{{< /math >}}

The sum is exact and finite, with no contraction assumption. Each entry of {{< math >}}$J^k${{< /math >}} adds up all {{< math >}}$k${{< /math >}}-hop paths, so the series is the chain rule, grouped by hop count. With {{< math >}}$u = \partial\mathcal{L}/\partial z${{< /math >}}, the part of the gradient that flows through the state {{< math >}}$z${{< /math >}} is

{{< math >}}
$$
g = \sum_{k=0}^{n-1} g_k, \qquad g_k = u^\top J^k\,\frac{\partial F}{\partial\theta}
$$
{{< /math >}}

This is where implicit and explicit differ most visibly. The classic loop's {{< math >}}$J${{< /math >}} is also lower-triangular, but its diagonal blocks are nonzero and {{< math >}}$J^n \ne 0${{< /math >}}: along the same-position direction the series never terminates, and it converges only under contraction.

## 6. Which terms training keeps

Unrolling the training passes and differentiating gives the same structure, with each {{< math >}}$J${{< /math >}} evaluated at the corresponding iterate. The number of pass boundaries the gradient crosses sets the last term it keeps:

| Training setup | Keeps |
|---|---|
| Detach at the feedback | {{< math >}}$g_0${{< /math >}} |
| 2 passes, open gradient | {{< math >}}$g_0 + g_1${{< /math >}} |
| 3 passes, open gradient | {{< math >}}$g_0 + g_1 + g_2${{< /math >}} |
| Cross {{< math >}}$K${{< /math >}} boundaries | {{< math >}}$g_0 + \cdots + g_K${{< /math >}} |

MoLT's 2 loops fall in the first two rows, and FBT's two-pass and three-pass batches in the second and third.

<details class="spoiler">
<summary>Which runs detach, and where this correspondence is already stated</summary>

MoLT's ablations use an open gradient, while the checkpoints for its decoding comparison are detached; FBT does not detach. FBT already states this correspondence in its Section 5.2: backpropagating through {{< math >}}$K${{< /math >}} passes keeps paths of up to {{< math >}}$K-1${{< /math >}} hops. This note only writes it out as an explicit series. Mozer et al. also note that indefinite state tracking needs a sequential dependency in training that rules out parallelizing across the sequence, and truncated gradients are one of the ways out they suggest.

</details>

The truncation error is {{< math >}}$\sum_{k\gt K} g_k${{< /math >}}. {{< math >}}$J^n = 0${{< /math >}} makes this sum finite. It does not make it small. The simplest example: each position reads only the previous one with gain {{< math >}}$a${{< /math >}}, so {{< math >}}$J = aS${{< /math >}} where {{< math >}}$S${{< /math >}} shifts a vector down by one. Then {{< math >}}$\|J^k\| = a^k${{< /math >}} until {{< math >}}$k = n${{< /math >}}, where it drops to 0.

{{< livefig "loop-trunc" `**Figure 5. Toy model <i>J</i> = <i>aS</i>, <i>n</i> = 16.** In all three regimes every eigenvalue of <i>J</i> is 0, so the spectral radius says nothing. For <i>a</i> &lt; 1 the tail is about <i>a</i><sup><i>K</i>+1</sup>/(1 − <i>a</i>) and a few terms are enough. For <i>a</i> &gt; 1 the terms grow exponentially until <i>k</i> = <i>n</i> − 1 and only then vanish, which is the exploding gradient of an RNN. The quantity to watch is ‖<i>J</i><sup><i>k</i></sup>‖ as a function of <i>k</i>.` 365 `Toy model J = aS, n = 16` >}}

In a real model the quantity to measure is

{{< math >}}
$$
a_k = \frac{\big\|u^\top J^k\big\|}{\|u\|}
$$
{{< /math >}}

Each multiplication of the row vector by {{< math >}}$J${{< /math >}} is one backward pass through one sweep, so {{< math >}}$k${{< /math >}} backward passes give {{< math >}}$a_k${{< /math >}}; in the toy model above it is about {{< math >}}$a^k${{< /math >}}. Forward convergence is governed by the same object: to first order, an error {{< math >}}$\delta${{< /math >}} in the initial guess becomes {{< math >}}$J^k\delta${{< /math >}} after {{< math >}}$k${{< /math >}} sweeps, which is what Figure 2 draws. **Gradient truncation and Jacobi convergence are the same {{< math >}}$J${{< /math >}}, multiplied by a vector from the left in one case and from the right in the other.**

<details class="spoiler">
<summary>Numerical check: the series and its truncations</summary>

On small 2-layer models with random weights (double precision, 3 seeds): the diagonal blocks of {{< math >}}$J${{< /math >}} and everything above them are exactly 0 and {{< math >}}$J^n${{< /math >}} is exactly 0, while {{< math >}}$\|J\|${{< /math >}} is between 1.5 and 2.2, larger than 1. The sum {{< math >}}$\sum_k g_k${{< /math >}} computed term by term, plus the direct term that does not pass through the state, equals the derivative of sequential decoding bit for bit; the gradient through {{< math >}}$K+1${{< /math >}} passes unrolled from the fixed point is exactly {{< math >}}$g_0 + \cdots + g_K${{< /math >}}. In these models the cosine between the truncated and the exact gradient is 0.85–0.96, 0.96–0.99 and above 0.99 for {{< math >}}$K = 0, 1, 2${{< /math >}}.

</details>

There is a real tension here. If {{< math >}}$a_k${{< /math >}} decays fast, the truncated gradient is nearly unbiased and training is cheap, but the model is barely using multi-hop feedback. If {{< math >}}$a_k${{< /math >}} decays slowly, the model is doing deep serial computation, but the truncated gradient is biased. This is the old truncated-BPTT problem from RNNs, with hops in place of time steps.

### Reading and writing

{{< math >}}$g_0${{< /math >}} treats earlier states as constants, so it only teaches the current position how to **read**. The terms with {{< math >}}$k \ge 1${{< /math >}} teach earlier positions what to **write**. There are two kinds of content to write:

- **Something the writer's own loss already demands.** Then {{< math >}}$g_0${{< /math >}} is enough. With a next-token loss at every position this is often the case. The LRT paper starts from exactly this point: upper-layer states are already trained toward next-token prediction, so they are useful to the next position as they are.
- **Something useful only to later positions, and useless for the writer's own prediction.** Then only the hop terms ask for it to be written. This is a latent scratchpad, which is exactly what latent reasoning needs.

Both kinds are real. FBT's ablation is direct evidence: with the cross-pass gradient detached, the second pass brings a much smaller gain. {{< math >}}$g_0${{< /math >}} alone still helps, but {{< math >}}$g_1${{< /math >}} is clearly worth more.

<span class="claim-tag claim-tag--i">Inference</span> Truncation is not a wall: parameters are shared across positions, so a truncated gradient can sometimes bootstrap chains longer than its window. But it is biased, with no guarantee. The toy experiment in Section 8 shows both this bootstrapping and a case where it fails.

## 7. Can decoding go faster?

Decoding already takes one traversal per token. At a fixed cost per traversal there are only two ways to go faster: generate fewer tokens, or confirm several tokens per traversal. The first is what feedback architectures aim at in the first place, and it has to be realized in post-training (item 6 of Section 9). This section is about the second.

### One family: guess a block, verify it in one parallel pass

[Speculative decoding](https://arxiv.org/abs/2211.17192), [Medusa](https://arxiv.org/abs/2401.10774), [EAGLE](https://arxiv.org/abs/2401.15077), [DFlash](https://arxiv.org/abs/2602.06036) and [Jacobi decoding](https://arxiv.org/abs/2305.10427) all run the same loop. First **draft** the next {{< math >}}$k${{< /math >}} tokens cheaply; then let the target model compute its outputs at those {{< math >}}$k${{< /math >}} positions in **one parallel pass**; finally keep the longest prefix that agrees with the target model, plus the one next token the target model supplies itself. They differ only in where the draft comes from. A method is called lossless when its acceptance rule keeps the output distribution of token-by-token decoding.

{{< livefig "loop-draft" `**Figure 6. One loop, five draft sources.** White squares are the existing context, orange is the draft, green is what the target model confirmed. Switching the source changes only how the draft is produced; verification and acceptance are identical. Accepting 3 draft tokens plus 1 from the target model itself (marked +1) is a sketch, not an actual acceptance length.` 429 `One loop, five draft sources` >}}

<details class="spoiler">
<summary>How much each method buys, and the acceptance rules</summary>

The speedup of one round is roughly the number of accepted tokens divided by the cost of the round. In one table of the DFlash paper (Qwen3, temperature 0), EAGLE-3 accepts about 3 to 3.5 tokens per round for a speedup of 1.8× to 2.1×; DFlash accepts about 6.5 per round for a speedup of 4.9×. Jacobi decoding needs no extra model but gains almost nothing on LLMs (the [CLLM](https://arxiv.org/abs/2403.00835) paper reports 1.0× to 1.1×). CLLM fine-tunes the model so that one iteration jumps further and reports 2.4× to 3.4×, but its own comparison table marks it as not lossless.

DFlash's [reference implementation](https://github.com/z-lab/dflash/blob/07ebd93db9f472af339b644bb70221ad8428328a/dflash/model.py) accepts, at temperature 0, the longest prefix that equals the target model's argmax, and under sampling uses the accept-and-resample rule of speculative sampling. Medusa's default typical acceptance is the exception: it does not require matching the original model's distribution. “Draft first, then verify in parallel” is the standard summary; see the [survey by Xia et al.](https://arxiv.org/abs/2401.07851) [Lookahead decoding](https://arxiv.org/abs/2402.02057) is a variant of Jacobi decoding that drafts from n-grams seen along the trajectory.

</details>

### Feedback models get stuck at verification

For a standard transformer, once the draft tokens are given, the parallel pass is exact. For a feedback model it is not: the output at position {{< math >}}$t${{< /math >}} also depends on {{< math >}}$z_{t-1}${{< /math >}}, and {{< math >}}$z_{t-1}${{< /math >}} exists only after the previous position has been computed. So one pass confirms exactly one token, and confirming {{< math >}}$k${{< /math >}} tokens takes {{< math >}}$k${{< /math >}} passes. This is the Jacobi staircase of Section 3.

{{< livefig "loop-verify" `**Figure 7. Passes needed to verify 6 draft tokens exactly.** Each row is one parallel forward pass of the target model. (a) Outputs depend only on tokens, so one pass makes everything exact. (b) Each position also needs the state of the previous position, so the exact region advances one cell per pass; orange cells used an inexact state and are only approximations. (c) Positions inside a block read only states from before the block, and one pass is enough again.` 433 `Passes needed to verify 6 draft tokens exactly` >}}

Letting the draft supply the states as well does not buy exactness: tokens are discrete, so a correct guess is exactly correct; states are continuous, so there can only be a tolerance. FBT states that it is incompatible with multi-token prediction, for exactly this reason: each token needs the previous token's hidden state. MoLT does not discuss the question. The classic loop, by contrast, suits it naturally: [LoopSpec](https://arxiv.org/abs/2609.17184) drafts from the states of shallow loops and claims losslessness under both greedy decoding and sampling, and [WaveFront Decoding](https://arxiv.org/abs/2609.23033) interleaves drafting and verification in the same batched calls. This is one more cost of moving the edge.

Approximate parallel solving is already in use, because prefilling a prompt is the same problem. MoLT needs 72.88 s to prefill 4,096 tokens sequentially and 0.0378 s with two parallel loops, with a CE difference of at most about 0.001. FBT estimates that {{< math >}}$K${{< /math >}} refinement passes on top of the initial one recover {{< math >}}$K${{< /math >}} hops, and that the error drops substantially after two forward passes and plateaus after three. <span class="claim-tag claim-tag--i">This note's analysis</span> So the quantity {{< math >}}$a_k${{< /math >}} from Section 6 governs four things: the bias of the truncated gradient, the convergence of Jacobi training, the cost of parallel verification, and the error of likelihoods evaluated in parallel, which post-training needs (item 6 of Section 9). Being easy to verify in parallel and making use of deep feedback pull in opposite directions, because both are set by the same {{< math >}}$a_k${{< /math >}}.

### Three tiers

<span class="claim-tag claim-tag--i">This note's analysis</span> Ordered by the size of the change. The first two are approximate; the third is exact.

1. **No retraining: Jacobi decoding.** Treat the tokens and states in a window as joint unknowns and update them in parallel, repeatedly, until the change falls below a tolerance. The initial states can come from the same weights with feedback switched off, and the initial tokens from any draft source in Figure 6. Its only guarantee is that, under greedy decoding, every sweep confirms at least one more position ([Santilli et al.](https://arxiv.org/abs/2305.10427) proved the same bound for standard models); going faster means accepting a tolerance.
2. **Light retraining: make the iteration converge faster.** Multi-pass training puts a loss on every pass, so it already teaches the model to predict correctly from an early iterate; replacing the tokens in the window by a draft as well gives the CLLM of this model class. FBT's proposal to predict the next latent gives the states a better starting point, which is exactly what EAGLE's head does. FBT also notes that its vLLM implementation follows the design of EAGLE and MTP, except that the hidden state goes back into the same model.
3. **Change the structure: coarsen the recurrence.** Let feedback cross only block boundaries, with ordinary attention inside a block. Inside a block there is no state left to guess, so one verification pass is exact and every draft source is lossless again.

### Coarsening the recurrence

Let each block hold {{< math >}}$B${{< /math >}} tokens and let {{< math >}}$Z_b${{< /math >}} be the state that block {{< math >}}$b${{< /math >}} feeds back. The equation becomes

{{< math >}}
$$
Z_b^* = F_\theta\big(x_{\le b},\; Z_{\lt b}^*\big), \qquad b = 1,\dots,n/B
$$
{{< /math >}}

It is still strictly lower-triangular, with blocks in place of positions. The earlier results carry over with {{< math >}}$n${{< /math >}} replaced by {{< math >}}$n/B${{< /math >}}: {{< math >}}$J^{n/B} = 0${{< /math >}}, and each Jacobi sweep advances by a whole block. {{< math >}}$B${{< /math >}} interpolates between FBT and MoLT-KV ({{< math >}}$B = 1${{< /math >}}) and the standard transformer ({{< math >}}$B = n${{< /math >}}).

{{< livefig "loop-coarse" `**Figure 8. Coarsening the recurrence (12 positions).** Orange arrows are feedback across blocks; grey lines are ordinary attention inside a block. <i>B</i> = 1 is FBT and MoLT-KV, and <i>B</i> = 12 (one block for the whole sequence) is the standard transformer. “Variable” plays decoding with <i>B</i><sub>max</sub> = 4: dashed circles are the positions computed in one pass (the first is an already confirmed token, the rest are drafts), and the part that is kept becomes a new block.` 306 `Coarsening the recurrence (12 positions)` >}}

- **What it buys.** One pass confirms up to {{< math >}}$B${{< /math >}} tokens exactly: the {{< math >}}$B-1${{< /math >}} draft tokens after the first position of the block, plus the one token the target model supplies itself. Prefill and likelihood evaluation take {{< math >}}$n/B${{< /math >}} sequential steps. Training can use exact forward substitution over blocks (parallel inside a block, sequential across blocks), so training sees exactly the states that decoding produces.
- **What it costs.** A hop is added only every {{< math >}}$B${{< /math >}} tokens, so serial depth falls from about {{< math >}}$t \cdot L${{< /math >}} to about {{< math >}}$(t/B) \cdot L${{< /math >}}. In the toy experiment of Section 8 this cost shows up as a sharp edge.

### Making *B* variable

In training, cut each sequence into blocks at random, with block lengths between 1 and {{< math >}}$B_{\max}${{< /math >}}; for any such cut the equation is still block strictly lower-triangular. One set of weights then supports the whole range, and decoding becomes natural: draft {{< math >}}$k \lt B_{\max}${{< /math >}} tokens and let the target model compute the first position of the block and these {{< math >}}$k${{< /math >}} drafts in one parallel pass, using the state from before the block started; the accepted drafts together with the first position become a block, and its states, already computed in that pass, serve directly as feedback for the next block (choose “variable” in Figure 8). This is lossless relative to the cut that actually happened. Blocks are long and hops few where drafts are easily accepted, and blocks are short and hops many where they are rejected, so serial depth is spent on the hard tokens automatically.

<details class="spoiler">
<summary>Which draft source fits: a DFlash-style drafter</summary>

<span class="claim-tag claim-tag--i">This note's analysis</span> Among the draft sources, a DFlash-style drafter fits best. Its block is one clean token followed by masked positions, and the drafter reads only target features from before the block, which is the same information structure as the coarsened recurrence. It projects target features into K and V for every drafter layer to read, the same wiring as MoLT-KV's memory KV, so the state a feedback model already caches can serve directly as conditioning; DFlash uses features from 5 layers, and whether one state is enough is an experimental question. At block length 16 and temperature 0 it accepts about 4 to 8 tokens per round, so {{< math >}}$B_{\max}${{< /math >}} can be 8 to 16. These numbers come from standard transformers.

</details>

None of this has been measured on a feedback model, and this note could not either. There are two risks: the output distribution depends on the cut, and therefore on the draft model; and the model must work at every delay and may learn to rely less on feedback (the tension of Section 6). Training with variable {{< math >}}$B${{< /math >}} is itself untested, although FBT already does something close: most of its batches run without feedback, and it reverts a random-length prefix to plain embeddings.

<details class="spoiler">
<summary>Numerical check: the staircase, one block, variable blocks</summary>

On small 2-layer models with random weights (double precision, 3 seeds): every sweep makes exactly one more position agree with the sequential solution (to within {{< math >}}$10^{-11}${{< /math >}}, i.e. rounding error), and the criterion “the prefix no longer changes” never fires early; the argmax, by contrast, often agrees everywhere several sweeps earlier, while the error of the states is still as large as the states themselves. With 6 positions in one block, a single verification pass agrees with the sequential solution at all of them. Decoding with variable block length ({{< math >}}$B_{\max} = 4${{< /math >}}) produced 24 tokens identical to token-by-token decoding under the same cut, in only 9 to 12 passes, with single-pass states within about {{< math >}}$10^{-15}${{< /math >}} of the sequential ones; compared with decoding at {{< math >}}$B = 1${{< /math >}}, 4 to 23 of the tokens differ, so the output does depend on the cut.

</details>

## 8. A toy experiment

To check the inferences made so far, this note trained small models on a synthetic task. The task is state tracking in the group {{< math >}}$S_3${{< /math >}}: each token is one of two generators, and the target at every position is the product so far (6 classes, chance is 0.167), with sequences of length 16. The model is a 2-layer, 32-dimensional FBT-style transformer. Each setting has 3 seeds and, unless the table says otherwise, 1000 steps, and evaluation always uses exact token-by-token decoding. Figure 9 shows accuracy by position; the numbers at the last position, with their spread over seeds, are in the fold under it.

{{< livefig "loop-toy" `**Figure 9. Toy experiment: accuracy by position.** The vertical axis is accuracy under exact decoding (mean of 3 seeds), the horizontal axis is position, and the grey horizontal line is chance. Move a finger or the pointer over a panel and the values at that position appear below it. (a) Without feedback the 2-layer model composes about 6 elements reliably; at <i>B</i> = 8 the end of the first block already has errors, and the second block falls to chance on top of them. (b) With only two passes and an open gradient, errors accumulate with position; detaching or a third pass keeps accuracy near 0.9.` 417 `Toy experiment: accuracy by position` >}}

<details class="spoiler">
<summary>Accuracy at the last position, all eight settings</summary>

Mean ± standard deviation over 3 seeds, under exact decoding.

| Training | Accuracy |
|---|---|
| exact training, {{< math >}}$B = 1, 2, 4${{< /math >}} | 1.00 |
| exact training, {{< math >}}$B = 8${{< /math >}} | 0.17 ± 0.01 |
| no feedback ({{< math >}}$B = 16${{< /math >}}) | 0.22 ± 0.03 |
| no feedback, 16× the steps (compute-matched to {{< math >}}$B = 1${{< /math >}}) | 0.88 ± 0.06 |
| 2 passes, detached | 0.89 ± 0.07 |
| 2 passes, open gradient | 0.32 ± 0.06 |
| 2 passes, with 3 passes on 10% of the steps | 0.62 ± 0.19 |
| 3 passes, open gradient | 0.92 ± 0.02 |

</details>

- **The cost of coarsening is a sharp edge.** For {{< math >}}$B \le 4${{< /math >}} the task is solved completely; at {{< math >}}$B = 8${{< /math >}} accuracy at the last position falls to chance, the same as without feedback. Inside a block the model is just a 2-layer transformer, and on this task it composes about 6 elements reliably (Figure 9a): 4 fit, 8 do not. Given 16 times the steps, which matches the compute of exact training at {{< math >}}$B = 1${{< /math >}}, the model without feedback reaches 0.88, still short of 1.0.
- **Truncated training does bootstrap.** Models trained with two detached passes, or with three passes, and then decoded as a 16-step recurrence, reach 0.89 to 0.92 at the last position, where the last training pass itself reaches only 0.29 to 0.67. This supports the inference in Section 6; the exception is the next item.
- **With only two passes, keeping the gradient open breaks extrapolation (Figure 9b).** At the trained depth, detached and open are about equal (0.29 vs 0.26); decoded as a deep recurrence they differ by 0.57, far more than the spread across seeds. A third pass repairs it, and mixing in three passes on 10% of the steps helps but is unstable. The two papers point the same way: FBT does not detach and needs three-pass batches; MoLT decodes in a single traversal from checkpoints trained with detached feedback, and two loops are enough. <span class="claim-tag claim-tag--i">Inference</span> With open gradients and only two passes, the loss of the later pass can reshape the state being read into a code that the map's own output never has to satisfy; detaching, or adding a pass that reads the map's own output, removes that freedom.

This is one task, tiny models and 3 seeds, with no tuning, and nothing here says the same holds for language models. One prediction written down before the runs (detached and open would be equal) was refuted by the result.

## 9. Evidence and open problems

The per-token cost of decoding is back to 1×. Six things are not solved.

<details class="spoiler">
<summary>What the two papers report, and the equal-compute arithmetic</summary>

|  | FBT (1B) | MoLT (U-MoLT, 700M) |
|---|---|---|
| Training | 1 to 3 passes; runs of 100B tokens and up average 1.28 to 1.5 | 2 loops: an initial guess plus 1 sweep |
| Cross-pass gradient | not detached; detaching makes the second pass's gain much smaller | both detached and open are used; no numbers compare them |
| Reported gain | about equal to a standard model trained on 1.5× more tokens (abstract); the comparison is in tokens, not compute | 1.7× token efficiency: reaches the baseline's 400B-token validation CE at 232.8B tokens |
| Stability of deep recursion | unstable past the trained depth with only 1–2-pass batches; with 3% three-pass batches, loss stays flat over 30 steps | proves the fixed point is unique and reached in finitely many loops; single-traversal decoding and 2-loop CE differ by 0.0002 on average (8 windows, 7,168 targets, range −0.0005 to +0.0014) |

The two papers use different baselines and setups, so the columns cannot be compared head to head.

The arithmetic behind item 1 below. By MoLT's own numbers, {{< math >}}$232.8 / 400 \times 2.01 \approx 1.17${{< /math >}}: U-MoLT spent about 1.17 times the baseline's FLOPs to reach the same CE; that reading is taken mid-training, and the authors note that a strict comparison needs a dedicated run decayed to completion. FBT's training compute per token is 1.28 to 1.5 times that of a standard model and buys about 1.5× the tokens, a ratio between 1.0 and 1.17.

</details>

1. **The gain at equal compute.** Both papers compare in tokens. By rough arithmetic on their own numbers, to reach the same CE U-MoLT spends about 17% more compute than its baseline, and FBT between the same and about 15% less. The cleanest control is [SMELT](https://arxiv.org/abs/2609.01343), a classic design that loops the middle half of the layers twice: with per-token FLOPs, parameters, and KV cache all closely matched, it saves 6.8–18.0% of training FLOPs on the compute-optimal frontier.
2. **How many hops are worth training.** {{< math >}}$g_1${{< /math >}} matters, as FBT's ablation shows. What about deeper ones? MoLT's authors point out that 2-loop training does not train longer recursion; in FBT the first extra prefill pass gives most of the gain and further passes give diminishing returns. Whether higher hops are simply useless for language modeling, or have just never been trained, cannot be told apart yet.
3. **Why deep recursion is stable.** FBT needs a small share of three-pass batches to be stable, and the authors say the reason is unclear. MoLT's authors are more direct about their own setting: with only 2 loops in training, the map never reads its own outputs during training, which is the hardest case for extrapolation. The safeguards they list are a shared readout with a loss on every loop, restarting from the embedding, and normalizing the output, and the CE comparison in the table above is their check. There is one more difference: MoLT's decoding comparison uses checkpoints trained with detached feedback, and FBT does not detach. In the toy experiment of Section 8, exactly this difference decided whether two-pass training extrapolates.
4. **Capability or regularization.** Does the model actually use depth along the sequence, or does it only get weight sharing plus extra supervision as a regularizer? CE alone cannot tell. FBT's probes show the target state is linearly decodable, and the authors note that this alone does not imply better output.
5. **Principled training.** FBT's pass schedule is hand-tuned, and the authors list Jacobi convergence diagnostics as future work. Neither paper measures {{< math >}}$a_k${{< /math >}}, and neither tries [unbiased truncation](https://arxiv.org/abs/1705.08209): sample {{< math >}}$K${{< /math >}}, let {{< math >}}$p_k = \Pr(K \ge k)${{< /math >}}, and use {{< math >}}$\hat g = \sum_{k \le K} g_k / p_k${{< /math >}}, which satisfies {{< math >}}$\mathbb{E}[\hat g] = g${{< /math >}} and is paid for in variance.
6. **Parallel evaluation: post-training and faster decoding.** This is the problem of Section 7 again. FBT lists post-training as a limitation itself and offers two untested ideas: reuse the states recorded at sampling time (parallel but biased), or run {{< math >}}$K${{< /math >}} parallel refinement passes (Section 7). Its base models produce shorter reasoning traces on math problems, the effect is no longer clear after instruction tuning, and the authors' hypothesis is that off-policy examples bring the verbalized style back. <span class="claim-tag claim-tag--i">Inference</span> For RL fine-tuning, an approximate parallel evaluation means that sampling and training assign different per-token probabilities. The three tiers of Section 7 are likewise untested on language models.

This note's own experiments leave five things undone: the kind of task where the written content only matters to later positions, unbiased truncation, training with variable {{< math >}}$B${{< /math >}}, a DFlash-style drafter on a feedback model, and measuring {{< math >}}$a_k${{< /math >}} on the released checkpoints.

## 10. Notes and sources

<div class="post-note">

Every paper was checked by looking up specific questions in the source, not by reading it end to end. For FBT, MoLT, PLT, LRT, Mozer et al., Medusa, EAGLE, CLLM and DFlash the full text was consulted, and DFlash's acceptance rule was read from the code; for the rest, the abstract or individual passages. FBT's abstract says about 1.5×, while its introduction also speaks of baselines trained on twice the tokens; this note uses the abstract's figure. This note has only two experiments, both small: the numerical checks on random-weight models (Sections 6 and 7) and the toy training of Section 8. The code, the record of every run and the hypotheses written down beforehand are here: [ledger](toy/ledger.md.txt), [model.py](toy/model.py.txt), [structural.py](toy/structural.py.txt), [train.py](toy/train.py.txt), [runs.jsonl](toy/runs.jsonl.txt). Paragraphs marked “Inference” or “This note's analysis” are interpretation. This note's own framing consists of: implicit versus explicit, PLT as the bridge, putting MoLT and FBT under one equation, writing the correspondence between passes and hops as an explicit finite series (the correspondence itself is already noted by FBT), and, in Section 7, the three tiers, the coarsened recurrence, variable {{< math >}}$B${{< /math >}} and its correspondence with DFlash. Only the sources listed below were consulted, so no claim is made that these have no precedent.

</div>

- Zhu et al., [Mixture-of-Loops Transformer](https://arxiv.org/abs/2611.34923), arXiv 2611.34923 (2026).
- Wang et al., [Full-bandwidth transformer](https://arxiv.org/abs/2608.08888), arXiv 2608.08888 (2026).
- Wu et al., [Parallel Loop Transformer](https://arxiv.org/abs/2510.24824), arXiv 2510.24824 (2025).
- Huang et al., [Latent Recurrent Transformer](https://arxiv.org/abs/2605.26797), arXiv 2605.26797 (2026).
- Huang et al., [Trading Depth for Time in Recurrent Transformers](https://arxiv.org/abs/2609.21605), arXiv 2609.21605 (2026).
- Mozer, Siddiqui & Liu, [The Topological Trouble With Transformers](https://arxiv.org/abs/2604.17121), arXiv 2604.17121 (2026).
- Wu, Teng & Tu, [Parallel Continuous Chain-of-Thought with Jacobi Iteration](https://arxiv.org/abs/2506.18582) (EMNLP 2025).
- Santilli et al., [Accelerating Transformer Inference for Translation via Parallel Decoding](https://arxiv.org/abs/2305.10427) (ACL 2023).
- Cho et al., [LoopSpec](https://arxiv.org/abs/2609.17184), arXiv 2609.17184; Ha & Kim, [WaveFront Decoding](https://arxiv.org/abs/2609.23033), arXiv 2609.23033 (2026). Only the abstracts of these two were read.
- Leviathan, Kalman & Matias, [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) (ICML 2023).
- Cai et al., [Medusa](https://arxiv.org/abs/2401.10774), arXiv 2401.10774 (2024).
- Li et al., [EAGLE](https://arxiv.org/abs/2401.15077), arXiv 2401.15077 (2024).
- Chen, Liang & Liu, [DFlash: Block Diffusion for Flash Speculative Decoding](https://arxiv.org/abs/2602.06036) (ICML 2026).
- Kou et al., [CLLM: Consistency Large Language Models](https://arxiv.org/abs/2403.00835), arXiv 2403.00835 (2024).
- Fu et al., [Lookahead Decoding](https://arxiv.org/abs/2402.02057), arXiv 2402.02057 (2024).
- Xia et al., [A Comprehensive Survey of Speculative Decoding](https://arxiv.org/abs/2401.07851) (ACL 2024 Findings).
- Wang et al., [SMELT: Scaling Laws for Compute-Matched MoE Looped Transformers](https://arxiv.org/abs/2609.01343), arXiv 2609.01343 (2026).
- Dehghani et al., [Universal Transformers](https://arxiv.org/abs/1807.03819) (2018).
- Fan et al., [Addressing Some Limitations of Transformers with Feedback Memory](https://arxiv.org/abs/2002.09402) (2020).
- Bai, Kolter & Koltun, [Deep Equilibrium Models](https://arxiv.org/abs/1909.01377) (2019).
- Tallec & Ollivier, [Unbiasing Truncated Backpropagation Through Time](https://arxiv.org/abs/1705.08209) (2017).
