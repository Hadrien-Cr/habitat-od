# Map-guided annotation: notation

The notation for `tests/test_explore_annotate/`: the mapping that builds belief objects from per-step detections (`timeline.py`,
`concept_graph.py`), the classification of the resolved objects (`build_dataset.classified_map`), the uncertainty
signals (`build_graph.py`) and selection under an oracle budget (`graph_viewer.html`). Values are the
`procthor_train20sc` collection config and `ConceptGraphConfig`/`ResolveConfig` defaults.

## 1. Steps and detections (nodes)

- Steps $t = 1, \dots, T$, each with an RGB frame $I_t$, depth $D_t$ and camera pose $\mathbf{T}_t \in SE(3)$.
- Detections at step $t$: $d_{t,i}$, $i = 1, \dots, N_t$, from class-agnostic Detic (SAM masks). Each has
  - objectness $s_{t,i} \ge \tau_s = 0.3$, kept through class-agnostic NMS (IoU 0.5), with **rank $i$ ordered by decreasing $s_{t,i}$**;
  - mask $M_{t,i}$ and box $\beta_{t,i}$;
  - normalised region embedding $\mathbf{f}_{t,i} \in \mathbb{S}^{511}$ (Detic's CLIP-space box feature).
- Lifting: $P_{t,i} = \pi^{-1}(M_{t,i}, D_t, \mathbf{T}_t) \setminus (\text{floor} \cup \text{background walls})$, voxelised at $\nu = 2.5$ cm.
  A detection becomes a candidate node only if
  $$\frac{|M_{t,i} \cap \{D_t \in (d_{\min}, d_{\max})\}|}{|I_t|} \ge 5\cdot10^{-4} \quad\text{(else `no_depth`)}, \qquad |P_{t,i}| \ge n_{\min} = 10 \quad\text{(else `too_few_points`)}.$$

## 2. Belief objects and fusion

- Beliefs after step $t$: $\mathcal{B}_t = \{b_k\}$, with $b_k = (X_k, \mathbf{f}_k, o_k, S_k)$:
  - points $X_k$;
  - detection-weighted mean embedding $\mathbf{f}_k$ and objectness $o_k$;
  - **members** $S_k \subseteq \{(t, i)\}$, the detections it holds.
- Fusion is one operator per step, $\mathcal{B}_t = F(\mathcal{B}_{t-1}, \{d_{t,i}\}_i)$ (`add_processed`).
  - **Association.** Detections go in descending priority $s_{t,i}\sqrt{|M_{t,i}| / |I_t|}$. Each is matched against $\mathcal{B}_{t-1}$ and
    the beliefs the step's earlier detections claimed, with
    $$\operatorname{sim}(d, b) = \begin{cases} \operatorname{IoU}_{\text{view}}(P_d, X_b) + \cos(\mathbf{f}_d, \mathbf{f}_b) & \text{if } \operatorname{IoU}_{\text{view}} \ge 0.1 \\ 0 & \text{otherwise} \end{cases}
    \qquad a_{t,i} = \arg\max_k \operatorname{sim}(d_{t,i}, b_k),$$
    where $\operatorname{IoU}_{\text{view}}$ only counts the part of $X_b$ seen from $\mathbf{T}_t$, and $\operatorname{sim} \in [0, 2]$.
    - A belief takes at most one detection per step, the first to claim it: $|S_k \cap \{(t, \cdot)\}| \le 1$.
    - $d_{t,i}$ joins $b_{a_{t,i}}$ (`fused`) unless the step already gave $b_{a_{t,i}}$ a detection, in which case it joins
      none (`dropped`, an edge to the detection whose claim came first).
    - With $\max_k \operatorname{sim} = 0$ it starts a new belief (`new`), unless it lies inside a belief claimed this step
      by the merge test below, $\operatorname{mrg}(P_{t,i}, b_k) > 1.2$ (`dropped`).
    - One whose points lie on smaller nearby beliefs, leaving too few, also joins none (`absorbed`).
  - **Merge.** $b_j$ is merged into $b_k$ when
    $$\operatorname{mrg}(b_j, b_k) = \operatorname{ov}(X_j, X_k) + \cos(\mathbf{f}_j, \mathbf{f}_k) > 1.2, \qquad \operatorname{ov} > 0.5,\ \cos > 0.5,$$
    where $\operatorname{ov}$ is the share of $X_j$ within $\nu$ of $X_k$, and $S_k \leftarrow S_k \cup S_j$; never two beliefs that both
    took a detection at step $t$.
- **Association uncertainty** (SPAM's edge entropy, for our greedy assignment): the margin
  $$m_{t,i} = \operatorname{sim}_{(1)} - \operatorname{sim}_{(2)},$$
  shown as best / second on each node in `timeline.html`.

## 3. Resolved objects and their views

- After exploration, the resolve step $R(\mathcal{B}_T) = \{\omega_k\}_{k \in \mathcal{K}}$ keeps objects with
  - $\ge 3$ detections;
  - points seen in $\ge 2$ detections;
  - after denoising, shared-point voting, and merging adjacent parts (within 5 cm and $\cos \ge 0.9$).
- **Visible frames** $V_k$: the steps where $\omega_k$ is raytraced visible, i.e. visible fraction $\ge 0.2$ and occlusion $\le 0.5$.
  **Detected frames**: $F_k = \{t : (t, \cdot) \in S_k\}$.
- Detection rate $r_k = |F_k \cap V_k| / |V_k|$. Kept if $r_k \ge 0.1$.
- Foreground probability $p_k = r_k \, o_k$.

## 4. Classification

- For each view $v \in V_k$, with the mask box's embedding $\mathbf{f}_{k,v}$ and class prompts $\mathbf{W} = [\mathbf{w}_c]$ ("a $c$"):
  $$\mathbf{q}_{k,v} = \operatorname{softmax}(\lambda\, \mathbf{W}^\top \mathbf{f}_{k,v}),$$
  where $\lambda$ is Detic's temperature.
- Size plausibility $\mathbf{z}_k \in \{0,1\}^C$: the object's extent lies within the class's size range, widened ×2 each way.
- Object scores and class:
  $$\mathbf{y}_k = p_k \cdot \frac{1}{|V_k|}\sum_{v} \mathbf{q}_{k,v} \odot \mathbf{z}_k, \qquad \hat c_k = \arg\max_c \mathbf{y}_{k,c}.$$
  This is $p(\text{object}) \cdot p(\text{class} \mid \text{object})$.
- Renormalised views: $\tilde{\mathbf{q}}_{k,v} = \mathbf{q}_{k,v} \odot \mathbf{z}_k / \lVert \mathbf{q}_{k,v} \odot \mathbf{z}_k \rVert_1$, with mean $\bar{\mathbf{q}}_k$.

## 5. Uncertainty signals (each in $[0,1]$, higher = more worth labelling)

| signal | definition |
|---|---|
| miss fraction | $u^{\text{miss}}_k = 1 - r_k$ |
| foreground entropy | $u^{\text{fg}}_k = H_b(p_k)$, $H_b(p) = -p\log_2 p - (1-p)\log_2(1-p)$ |
| class entropy | $u^{\text{H}}_k = H(\bar{\mathbf{q}}_k) / \log C$ |
| margin | $u^{\text{m}}_k = 1 - (\bar q_{k,(1)} - \bar q_{k,(2)})$ |
| view disagreement | $u^{\text{dis}}_k = \frac{1}{\lvert V_k \rvert}\sum_v \mathbb{1}[\arg\max \tilde{\mathbf{q}}_{k,v} \ne \hat c_k]$ |
| class switches | $u^{\text{sw}}_k = \frac{1}{\lvert V_k \rvert - 1}\sum_{j} \mathbb{1}[\arg\max \tilde{\mathbf{q}}_{k,v_{j+1}} \ne \arg\max \tilde{\mathbf{q}}_{k,v_j}]$, views in step order |
| mutual information | $u^{\text{MI}}_k = \big[H(\bar{\mathbf{q}}_k) - \frac{1}{\lvert V_k \rvert}\sum_v H(\tilde{\mathbf{q}}_{k,v})\big] / \log C$ (BALD over views) |
| edge uncertainty | $u^{\text{E}}_k = \max_{j \in \mathcal{N}(k)} H_b\big(\sigma((\cos(\mathbf{f}_k, \mathbf{f}_j) - 0.9) / 0.05)\big)$, $\mathcal{N}(k)$: objects within 10 cm |

## 6. Selection, propagation and gain

- **Oracle error** of an object, from a class-agnostic 3D box match to ground truth $g(k)$ (IoU $\ge 0.25$):
  $$e_k = \begin{cases} \text{FP} & \text{no match} \\ \text{cls} & c^*_{g(k)} \ne \hat c_k \\ \text{ok} & \text{otherwise} \end{cases}$$
- **Score**, with weights $\mathbf{w} \ge 0$: $u_k = \sum_s w_s u^s_k$ (weighted sum) or $\max_s w_s u^s_k$ (weighted max).
  - "SPAM" preset: $\max(u^{\text{fg}}, u^{\text{H}}, u^{\text{E}})$.
- **Selection** under budget $\rho$: $A_\rho = \operatorname{top}_{\lceil \rho |\mathcal{K}| \rceil}(u)$.
- **Propagation.** One label on $\omega_k$ fixes all its views, $\{(t, \omega_k) : t \in V_k\}$.
- **Gain**, counted in objects or in views:
  $$G(A) = \sum_{k \in A} \mathbb{1}[e_k \ne \text{ok}] \quad\text{or}\quad G_V(A) = \sum_{k \in A} \mathbb{1}[e_k \ne \text{ok}]\,|V_k|$$
- **Normalised AUC**, against the oracle ranking (by $\mathbb{1}[e_k \ne \text{ok}]$): $\sum_{n} G(A_n) / \sum_n G(A^{\text{oracle}}_n)$.
- Not selectable: ground truths no belief matches. They are misses of the mapping, upstream of selection.

## 7. Towards SPAM's formulation (open)

- SPAM labels a graph $G = (\mathcal{V}, \mathcal{E})$:
  - nodes are detections $d_{t,i}$ (is it an object?);
  - edges are association hypotheses (same object?);
  - the edges are predicted by a GNN and solved jointly, and labels go to the nodes and edges of highest entropy.
- Our $F$ is greedy and per step, so its counterpart is:
  - **node queries:** validity or class of $d_{t,i}$, or of $\omega_k$ (§6);
  - **edge queries:** confirm $a_{t,i}$ when $m_{t,i}$ is small, or a merge.
- One answer then re-runs $F$ from step $t$ on, which is SPAM's cascading effect.
- **Budget in clicks:** $B = c_{\text{node}} n_{\text{node}} + c_{\text{edge}} n_{\text{edge}}$, comparable with the K-shot sets at equal oracle labels.
