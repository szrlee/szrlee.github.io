---
title: "What Averages the Noise?"
subtitle: "Language-model RL dropped the critic. Games kept it. Go added search. Self-training keeps what passes and imitates it. One number makes sense of all four: the signal-to-noise ratio of the gradient."
og_subtitle: "Language-model RL dropped the critic. Games kept it. Go added search. Self-training keeps what passes and imitates it."
summary: "Language-model RL dropped the critic, games kept it, Go added search, and self-training filters and imitates. One number makes sense of all four: the signal-to-noise ratio of the gradient. A batch divides the noise, nothing divides the bias, and what counts as a sample is the unit on which the weight is a new, uncorrelated draw."
authors:
  - admin
tags:
  - Reinforcement Learning
  - Policy Gradient
  - Language Models
  - Variance Reduction
  - Off-Policy
categories:
  - Research
  - Theory
date: '2026-11-30T00:00:00Z'
lastmod: '2026-11-30T00:00:00Z'
math: true
draft: false

citation: |
  @online{li-2026-what-averages-the-noise,
    title  = {What Averages the Noise?},
    author = {Li, Yingru},
    year   = {2026},
    month  = nov,
    url    = {https://richardli.xyz/post/what-averages-the-noise/}
  }

sidebar:
  toc: true
---

{{% callout note %}}
- **One number measures how far an update gets:** SNR(*B*) = ‖*G*‖² / (‖*b*‖² + tr Σ / *B*), with *G* the true gradient, *b* the estimate's bias, Σ its covariance and *B* the batch. A batch divides the noise. Nothing divides the bias.
- **A response is one draw.** Under an outcome reward every token carries the same random number, at most one bit. Tokens add noise. Only independent responses average it.
- **A token's signal is its own step**, the change it makes to the chance of passing. A baseline that sees the prefix removes the steps before it. A critic removes the steps after it, and pays in bias.
- **The critic wins below a crossover batch *B*<sup>∗</sup>.** Long responses raise *B*<sup>∗</sup> only if the critic knows which tokens do not matter. Read this way, games kept the critic because their batches sit far below *B*<sup>∗</sup>.
- **Go, and self-training loops in language models, change the target.** They improve the policy by search or by filtering, then imitate. Search replaces the estimator and buys SNR with compute. Filtering keeps the estimator's form and buys SNR with stored data, which a policy gradient can reuse only inside a trust region. Both pay in bias.
{{% /callout %}}

*The figures play on their own. Step through them with the arrows, or drag the sliders. Every number in Figures 1 to 3 and 6 is computed live from one running example.*

## 1. One number

**How far an update gets depends on how close the batch gradient lands to the true one.**

> **Running example.** A response has 12 tokens. Three are **forks**: the policy picks the right token with probability 0.8, and the response passes ($R=1$) only if all three are right, so {{< math >}}$\mathbb E[R]=0.51${{< /math >}}. The other nine are **filler**: a coin flip between two harmless tokens, A and B. The policy has two parameters. {{< math >}}$\theta_1${{< /math >}} tilts every fork toward the right token. {{< math >}}$\theta_2${{< /math >}} tilts every filler token toward A. Only {{< math >}}$\theta_1${{< /math >}} changes the reward, so the true gradient {{< math >}}$G${{< /math >}} points along {{< math >}}$\theta_1${{< /math >}}.

Every policy-gradient estimate has one form: the score of each token, {{< math >}}$c_t=\nabla_\theta\log\pi_\theta(y_t\mid s_t)${{< /math >}}, times a weight {{< math >}}$w_t${{< /math >}}, summed over the response. The usual weight is the outcome, {{< math >}}$w_t=R-\mathbb E[R]${{< /math >}}.

{{< livefig "watn-draw" `**Figure 1. A batch of responses, and where its gradient estimate lands.**` 480 `A batch of responses, and where its gradient estimate lands` >}}

The picture is the definition: the arrow's length squared over the circle's radius squared.

{{< math >}}
$$
\mathrm{SNR}(B)=\frac{\Vert G\Vert^2}{\mathbb E\,\Vert\hat g_B-G\Vert^2}=\frac{\Vert G\Vert^2}{\class{mjx-sig}{\Vert b\Vert^2}+\class{mjx-noise}{\mathrm{tr}\,\Sigma/B}}
$$
{{< /math >}}

| Symbol | Meaning |
|---|---|
| {{< math >}}$y_1,\dots,y_L${{< /math >}}, {{< math >}}$s_t${{< /math >}} | the tokens of one response; the prefix before token {{< math >}}$t${{< /math >}} |
| {{< math >}}$R${{< /math >}} | reward of the finished response, here pass or fail; the objective is {{< math >}}$J=\mathbb E[R]${{< /math >}} |
| {{< math >}}$c_t${{< /math >}} | score of token {{< math >}}$t${{< /math >}}, the gradient of its log-probability |
| {{< math >}}$\hat g=\sum_t w_t\,c_t${{< /math >}} | gradient estimate from one response. The weights {{< math >}}$w_t${{< /math >}} are the algorithm. |
| {{< math >}}$\hat g_B${{< /math >}} | the mean of {{< math >}}$\hat g${{< /math >}} over a batch of {{< math >}}$B${{< /math >}} independent responses, one dot |
| {{< math >}}$G,\ b,\ \Sigma${{< /math >}} | true gradient {{< math >}}$\nabla_\theta J${{< /math >}}; bias {{< math >}}$\mathbb E[\hat g]-G${{< /math >}}; covariance of {{< math >}}$\hat g${{< /math >}} |

With the best step size, one update gains a share {{< math >}}$\mathrm{SNR}/(1+\mathrm{SNR})${{< /math >}} of what the exact gradient would.<sup><a href="#n1">a</a></sup> The **noise** term falls with the batch. The **bias** term does not. The outcome weight has no bias, so {{< math >}}$\mathrm{SNR}=B/\nu${{< /math >}}, where {{< math >}}$\nu=\mathrm{tr}\,\Sigma/\Vert G\Vert^2${{< /math >}} is the number of responses at which signal equals noise.<sup><a href="#ref-mccandlish">1</a></sup> Each filler token adds noise in proportion to {{< math >}}$\mathrm{Var}(R)${{< /math >}} and nothing to {{< math >}}$G${{< /math >}}, so {{< math >}}$\nu${{< /math >}} grows with length.

**What counts as a sample is the unit on which the weight is a new, uncorrelated draw.**

| Unit | What it does to the noise |
|---|---|
| Token | adds to it under an outcome weight, so count the batch in responses |
| Response | averages it: {{< math >}}$1/B${{< /math >}} |
| Response in a group of {{< math >}}$n${{< /math >}} on one prompt | averages only the part that varies within the prompt: {{< math >}}$n_{\text{eff}}=\dfrac{n}{1+(n-1)\,\mathrm{corr}}\le\dfrac{1}{\mathrm{corr}}${{< /math >}} |
| Step {{< math >}}$\delta_t${{< /math >}} | averages it inside one response, if a critic supplies the steps (next section) |

corr is the correlation between the gradient estimates of two responses to the same prompt.

## 2. Signal sits on the diagonal

**The outcome is built in steps, and a token's own step is the only one that carries its signal.** Write {{< math >}}$V(s_t)=\mathbb E[R\mid s_t]${{< /math >}} for the value of a prefix and {{< math >}}$\delta_t=V(s_{t+1})-V(s_t)${{< /math >}} for the step token {{< math >}}$t${{< /math >}} causes.

{{< livefig "watn-steps" `**Figure 2. The outcome as a sum of steps, and the steps each token is charged for.**` 620 `The outcome as a sum of steps, and the steps each token is charged for` >}}

**The diagonal is how one bit is shared.** A pass/fail outcome carries at most one bit. When the response decides the outcome, the chain rule divides that bit among the tokens: {{< math >}}$H(R)=\sum_t I(R;\,y_t\mid s_t)${{< /math >}}, with {{< math >}}$H${{< /math >}} the entropy of the outcome and {{< math >}}$I${{< /math >}} the mutual information between the outcome and token {{< math >}}$t${{< /math >}}, given its prefix. In the example that is 0.25 + 0.29 + 0.46 bits for the three forks and none for the nine filler tokens. In variance the same split is {{< math >}}$\mathrm{Var}(R)=\sum_t\mathbb E[\delta_t^2]${{< /math >}}. The outcome weight hands every token the whole bit, and only its own share is about it.

Charging for the future adds exactly

{{< math >}}
$$
\Phi=\sum_t\sum_{u>t}\mathbb E\big[\Vert c_t\Vert^2\,\sigma^2(s_u)\big],\qquad \sigma^2(s_u)=\mathbb E[\delta_u^2\mid s_u],
$$
{{< /math >}}

to the summed per-token variances, on any task and under any baseline that sees only the prefix. With local credit, {{< math >}}$w_t=\delta_t${{< /math >}}, the step becomes the unit that averages the noise and filler tokens cost nothing: in the example {{< math >}}$\nu${{< /math >}} falls from 6.2 responses to 3.7 with the baseline {{< math >}}$V(s_t)${{< /math >}}, and to 0.56 with local credit.

## 3. A critic trades noise for bias

**A learned critic is wrong somewhere, and its error is a bias that no batch divides.**

{{< livefig "watn-cross" `**Figure 3. The outcome weight against a critic, as the batch grows.**` 500 `The outcome weight against a critic, as the batch grows` >}}

{{< math >}}
$$
B^\ast=\frac{\class{mjx-noise}{\mathrm{tr}\,\Sigma_{\text{outcome}}-\mathrm{tr}\,\Sigma_{\text{critic}}}}{\class{mjx-sig}{\Vert b\Vert^2}}
$$
{{< /math >}}

The crossover is the variance the critic saves over its squared bias, when the bias is orthogonal to {{< math >}}$G${{< /math >}}. With local credit only errors that *rank next tokens wrongly* count: an error shared by all next tokens is a baseline. A critic need not be learned. A check of partial work that returns its true value, a process reward, is a critic without the bias, and a judge that is off brings the bias back.

The same crossover shows in the more than 1,200 runs of Wei et al.: a critic generally leads at small batch, and the lead shrinks or reverses at large batch.<sup><a href="#ref-wei">3</a></sup> In my synthetic training runs the crossover came at a batch 2 to 35 times smaller than {{< math >}}$B^\ast${{< /math >}} in seven cases of eight, and could not be resolved in the eighth. Read {{< math >}}$B^\ast${{< /math >}} as a rough upper bound.

In a real run three measurements give it: each estimator's noise scale {{< math >}}$\nu=\mathrm{tr}\,\Sigma/\Vert\mathbb E\,\hat g\Vert^2${{< /math >}} and the angle {{< math >}}$\alpha${{< /math >}} between their mean gradients. Then {{< math >}}$B^\ast=(\nu_{\text{outcome}}\cos^2\alpha-\nu_{\text{critic}})/\sin^2\alpha${{< /math >}}.

## 4. Long responses need a critic that knows what does not matter

**Every extra token the policy is unsure about adds noise to the outcome weight. It adds bias to the critic too, unless the critic knows the token is harmless.**

{{< livefig "watn-len" `**Figure 4. The crossover batch against response length, for four critics.** <i>r</i> is the critic's ranking error at a filler token, relative to a fork. Exact one-step computation from the note: 16 forks that do not interact, padded with filler; the ranking error at a fork is 0.2 standard deviations of the fork's values, and errors at different tokens are independent.` 435 `The crossover batch against response length, for four critics` >}}

On a filler token the outcome weight pays noise in proportion to {{< math >}}$\mathrm{Var}(R)${{< /math >}}, and a critic that misranks its next tokens by {{< math >}}$\sigma_e${{< /math >}} pays squared bias in proportion to {{< math >}}$\sigma_e^2${{< /math >}}. If {{< math >}}$\sigma_e>0${{< /math >}} and the errors at different tokens are independent, long responses have

{{< math >}}
$$
B^\ast\ \longrightarrow\ m\,\frac{\mathrm{Var}(R)}{\sigma_e^2},
$$
{{< /math >}}

whatever the length, with {{< math >}}$m${{< /math >}} about the number of likely next tokens. When the same error repeats at tokens that share weights, the bias adds up instead and {{< math >}}$B^\ast${{< /math >}} falls with length. The critic of Figure 3 is of that kind: at an error of 0.05 its {{< math >}}$B^\ast${{< /math >}} is 53.5 at 12 tokens and 4.4 at 96.

## 5. Why games kept the critic

**In games and robotics {{< math >}}$B${{< /math >}} was far below {{< math >}}$B^\ast${{< /math >}}.** Every action is a decision, horizons run to thousands of steps and a batch holds few independent episodes, so the noise term is huge. One environment seen again and again makes the critic accurate, so the bias term is small. The critic also did two jobs that have nothing to do with noise: closing episodes too long to finish, and reusing off-policy data. Language-model RL with a verifier is the opposite on each count: a few forks, {{< math >}}$\mathrm{Var}(R)\le\tfrac14${{< /math >}}, thousands of cheap responses, and every prompt a new task for the critic.

**A learned critic adds no information.** Each response still brings at most one bit. {{< math >}}$V(s)${{< /math >}} is memory, a summary of earlier outcomes: it removes noise with bits already paid for, and what it remembers wrongly is the bias. With enough parallel episodes the critic can go even in robotics: evolution strategies trained a simulated humanoid from whole-episode returns alone on 1,440 workers.<sup><a href="#ref-es">4</a></sup>

## 6. Go: search replaces the estimator

**AlphaZero's policy never passes through {{< math >}}$\hat g=\sum_t w_t\,c_t${{< /math >}}.**

{{< livefig "watn-go" `**Figure 5. One Go position: policy gradient from finished games against one search.** Ticks: the true gradient. Bars are scaled to unit length. Band: middle half of 2,000 simulated runs. The search target here is a softmax of the moves' expected results (win +1, loss −1) at temperature 0.03, a stand-in for AlphaZero's visit counts.` 500 `One Go position: policy gradient from finished games against one search` >}}

From one game at a position {{< math >}}$s${{< /math >}}, policy gradient gets {{< math >}}$z\,c_a${{< /math >}}: the score of the one move {{< math >}}$a${{< /math >}} it played, times one result {{< math >}}$z=\pm1${{< /math >}}. Its SNR is at most about {{< math >}}$\mathrm{Var}_a\,Q(s,a)\big/\mathrm{Var}(z)${{< /math >}}, the spread of the moves' values over the spread of the result. The first AlphaGo improved its policy network this way, by policy gradient on the results of self-play games.<sup><a href="#ref-alphago">5</a></sup> AlphaGo Zero and AlphaZero dropped that step.<sup><a href="#ref-agz">6</a>,<a href="#ref-az">7</a></sup> They train the policy toward the output of search:

{{< math >}}
$$
\hat g_s^{\,\text{search}}=\sum_a\big(\pi^{\text{search}}(a\mid s)-\pi_\theta(a\mid s)\big)\,\kappa_a(s),
$$
{{< /math >}}

with {{< math >}}$\kappa_a${{< /math >}} the gradient of move {{< math >}}$a${{< /math >}}'s logit. The update has the form of supervised learning; the improvement comes from the search that writes the labels. Every move appears and the game's result does not, because lookahead with a value network at the leaves has already averaged the future. The result still trains the value head, by regression, and reaches the policy only through search: memory again. What is left to sample is the positions. Lookahead also works on the bias: it ranks the moves, the thing a critic gets wrong, with hundreds of evaluations instead of one.

The price is compute, 800 network evaluations per search,<sup><a href="#ref-az">7</a></sup> and a target that is a policy-improvement step, not {{< math >}}$\nabla_\theta J${{< /math >}}. In the figure policy gradient needs roughly 5,000 games, one evaluation each at this position, to match the stand-in for one search. The count depends on the stand-in's temperature, and moves by a few times either way. Search pays in Go because the simulator is exact, the value network sees one game again and again, and every move is a fork.

## 7. Filter, then imitate

**Language models run the same loop without a simulator: sample, keep what passes, imitate it.** What it buys shows when stored responses are reused.

{{< livefig "watn-sft" `**Figure 6. Reusing stored responses as the policy drifts.** Each dot is a stored response, placed by the share of A among its filler tokens; the axis is rescaled at each length so that the store keeps its width. Today's policy is the old one with both logits shifted by the drift: at 0.2 a fork moves from 80% to 83% and a filler token from 50% to 55%. Overlap is one minus the total variation distance between the two response distributions. Noise multipliers are exact, against fresh responses from today's policy. This example is kind to the cut estimates, because no token's job depends on its prefix: at drift 0.2 their bias is 7% of |<i>G</i>| (per-token ratio) and 5% (score centering), along <i>G</i>, at every length. It comes from the drift at the forks. The drift at the filler tokens, the one drawn here, adds none in this example. Filter, then imitate is compared with its own target, which is built from the store, so it sits at 1 by construction.` 510 `Reusing stored responses as the policy drifts` >}}

The gap between the store and today's policy is the per-token divergence summed over the response, so it grows with length, and every policy-gradient use of the store pays it. The full ratio pays in noise. A per-token ratio, or score centering with no ratio,<sup><a href="#ref-sc">8</a></sup> pays in bias, and the bounds on that bias grow with the length of the response.<sup><a href="#ref-trm">9</a></sup> So asynchronous policy gradient lives inside a trust region: the longer the response, the less the policy may move before its data is stale.

The filter-and-imitate loop steps outside it. Write {{< math >}}$\mu${{< /math >}} for the policy that wrote the stored responses and {{< math >}}$f(y)\ge0${{< /math >}} for the filter, 1 for a response that is kept. Imitating the kept responses follows

{{< math >}}
$$
\hat g_B=\frac1B\sum_{i=1}^{B}f(y_i)\sum_t c_t(y_i),\qquad
\mathbb E\,\hat g_B=Z\,\nabla_\theta\big[-\mathrm{KL}(q\,\Vert\,\pi_\theta)\big],\quad q(y)=\frac{\mu(y)\,f(y)}{Z},
$$
{{< /math >}}

with {{< math >}}$Z=\mathbb E_\mu[f]${{< /math >}}. The target {{< math >}}$q${{< /math >}} is a policy-improvement step: {{< math >}}$J(q)\ge J(\mu)${{< /math >}} whenever {{< math >}}$f${{< /math >}} rises with {{< math >}}$R${{< /math >}}.<sup><a href="#ref-rwr">10</a></sup> This is reinforcement learning with the improvement done by selection.<sup><a href="#ref-rest">11</a></sup>

**Per response nothing is gained.** Sampled on-policy with {{< math >}}$f=R${{< /math >}}, the first step is the policy gradient with a zero baseline, and every token of a kept response still carries the same weight. In the example its noise scale is {{< math >}}$\nu=13${{< /math >}} responses, against 6.2 with the baseline {{< math >}}$\mathbb E[R]${{< /math >}}. What it buys is reuse: the data can be stale and asynchronous, and {{< math >}}$B${{< /math >}} becomes the whole store.

**The price is bias.** The loop climbs one improvement step per round, capped at {{< math >}}$J(q)${{< /math >}}, and a filter that passes lucky or wrong responses writes them into the policy. Feedback that rewrites a failed response moves the loop from selection toward search.

## 8. Five ways to raise SNR

| Method | What it does to SNR | Where the bits come from | Price |
|---|---|---|---|
| Bigger batch | divides the noise by {{< math >}}$B${{< /math >}} | more responses, at most one bit each | sampling |
| Critic | removes {{< math >}}$\Phi${{< /math >}} from the noise | none new: memory of earlier outcomes | bias, from misranked next tokens |
| Process reward | cuts {{< math >}}$\Phi${{< /math >}} at each exact check of partial work | more per response: up to one bit per check | a judge for the steps; an inexact one brings the bias back |
| Search, then imitate | replaces the estimator: every move, no outcome | simulated play: a target on every move | compute, a simulator, the target's bias |
| Filter, then imitate | lifts the on-policy constraint: {{< math >}}$B${{< /math >}} is the whole store | stored bits, used again | bias: one improvement step per round, no credit inside a response |

Verifier-based RL takes the first road because it can. Long-horizon agents remove the conditions one at a time: thousands of steps, each a decision, expensive trajectories, few tries per task. That is the regime of games, and the critic comes back with it. On a terminal-agent task Wei et al. report a critic at batch 128 on par with the critic-free method at batch 512, at about a quarter of the estimated GPU-hours.<sup><a href="#ref-wei">3</a></sup>

**So what averages the noise?** Uncorrelated draws of the weight: responses under an outcome reward, steps once a critic supplies them, evaluations inside a search, stored responses in a filter-and-imitate loop. Each comes at its own price.

## What this rests on

Figures 1 to 3, 5 and 6 are exact computations and live simulations of toy models. Figure 4 is an exact one-step computation on a synthetic task whose forks do not interact. No language model is trained. {{< math >}}$\Phi${{< /math >}} is the gap in the summed per-token variances; when tokens share weights the total gap can differ: in the example it is 0.30 against {{< math >}}$\Phi=0.35${{< /math >}}. {{< math >}}$B^\ast${{< /math >}} is a one-step quantity, and in training the crossover mostly came at a smaller batch. Sections 5 to 7 read games, Go and self-training through these formulas; they are interpretations, not measurements. Proofs and simulations are in the note.<sup><a href="#ref-note">12</a></sup>

<span id="n1"></span><sup>a</sup> On a quadratic model of {{< math >}}$J${{< /math >}} with the same curvature in every direction, and for a bias orthogonal to {{< math >}}$G${{< /math >}}; a bias along {{< math >}}$G${{< /math >}} only rescales the step. The model charges for error in every direction, as shared weights and capped updates do. In the example the two directions are separate only so that they can be drawn.

## References

1. <span id="ref-mccandlish"></span>S. McCandlish, J. Kaplan, D. Amodei, et al. [An Empirical Model of Large-Batch Training](https://arxiv.org/abs/1812.06162). arXiv, 2018.
2. <span id="ref-gae"></span>J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel. [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438). ICLR 2016.
3. <span id="ref-wei"></span>J. Wei, G. Pu, J. Fan, Y. Xue, Y. Li. [To Critic Or Not To Critic](https://labs.scale.com/papers/to-critic-or-not-to-critic). Scale AI, 2026. [arXiv:2611.32013](https://arxiv.org/abs/2611.32013).
4. <span id="ref-es"></span>T. Salimans, J. Ho, X. Chen, S. Sidor, I. Sutskever. [Evolution Strategies as a Scalable Alternative to Reinforcement Learning](https://arxiv.org/abs/1703.03864). arXiv, 2017.
5. <span id="ref-alphago"></span>D. Silver, et al. Mastering the Game of Go with Deep Neural Networks and Tree Search. Nature, 2016.
6. <span id="ref-agz"></span>D. Silver, et al. Mastering the Game of Go without Human Knowledge. Nature, 2017.
7. <span id="ref-az"></span>D. Silver, et al. [Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm](https://arxiv.org/abs/1712.01815). arXiv, 2017.
8. <span id="ref-sc"></span>M. Marek, M. Ryabinin. [Score Centering Stabilizes Off-policy Reinforcement Learning](https://arxiv.org/abs/2609.20807). arXiv, 2026.
9. <span id="ref-trm"></span>Y. Li, J. Liu, et al. [Trust Region Masking for Long-Horizon LLM Reinforcement Learning](https://arxiv.org/abs/2512.23075). ICML 2026.
10. <span id="ref-rwr"></span>J. Peters, S. Schaal. Reinforcement Learning by Reward-Weighted Regression for Operational Space Control. ICML 2007.
11. <span id="ref-rest"></span>C. Gulcehre, et al. [Reinforced Self-Training (ReST) for Language Modeling](https://arxiv.org/abs/2308.08998). arXiv, 2023.
12. <span id="ref-note"></span>Y. Li. [A Note on Scaling Policy Gradient Methods: Tokens, Responses, and Forks](/uploads/paper/scaling_policy_gradient_note.pdf). 2026.
