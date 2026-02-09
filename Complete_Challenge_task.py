

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Feb  5 22:22:15 2026

@author: rabbiyayounas

PART 1:
  - Generate SBM graph (two buildings)
  - Assign long-tail advertisementness in [0,1]

PART 2:
  - Diffusion simulation (one day = one active student, chosen ∝ advertisementness)
  - Monte Carlo evaluation
  - Greedy Monte Carlo seed selection (k=4)
  - Baselines A, B, C, D

PART 3:
  - Model each user as an SLM-based agent 
  - Select one node and generate a persuasive message


"""

import numpy as np
import networkx as nx

# ============================================================
# STEP 1A: Generate SBM graph (two buildings)
# ============================================================
def generate_sbm_graph(
    n_block1=20,      
    n_block2=25,      
    p_in=0.2,         # Within-building connection probability
    p_out=0.05,       # Between-building connection probability
    seed=42,          # Seed for reproducibility
    max_tries=2000,   
):
   
    rng = np.random.default_rng(seed)

    sizes = [n_block1, n_block2]

    probs = [
        [p_in,  p_out],
        [p_out, p_in ],
    ]

    for _ in range(max_tries):
        attempt_seed = int(rng.integers(0, 1_000_000_000))
        G = nx.stochastic_block_model(sizes, probs, seed=attempt_seed)

        degrees = dict(G.degree())
        if min(degrees.values()) >= 1:
            for node in G.nodes():
                building = "Skaidrite Darius" if node < n_block1 else "Hanna Neumann"
                community = 0 if node < n_block1 else 1
                G.nodes[node]["building"] = building
                G.nodes[node]["community"] = community
            return G

    raise RuntimeError(f"Failed to generate a graph with no isolated nodes in {max_tries} tries.")


# ============================================================
# STEP 1B: Assign long-tail advertisementness values in [0,1]
# ============================================================
def assign_advertisementness_long_tail(
    G,
    seed=42,
    pareto_alpha=2.2
):
    """
    Assign each node an advertisementness in [0,1] using a long-tail distribution.
    """
    rng = np.random.default_rng(seed)
    n = G.number_of_nodes()

    raw = rng.pareto(a=pareto_alpha, size=n)

    lo = np.percentile(raw, 1)
    hi = np.percentile(raw, 99)
    clipped = np.clip(raw, lo, hi)

    scaled = (clipped - clipped.min()) / (clipped.max() - clipped.min() + 1e-12)

    for node, val in zip(G.nodes(), scaled):
        G.nodes[node]["advertisementness"] = float(val)

    return G

# ============================================================
# VISUALIZATION: SBM Graph
# ====================================================
import matplotlib.pyplot as plt

from matplotlib.patches import Patch

def plot_sbm_graph(
    G,
    layout_seed=42,
    with_labels=True,
    title="SBM Graph (communities + advertisementness)"
):
    """
    SBM visualization:
      - Grey = community 0
      - Green = community 1
      - Node size = advertisementness
      - Text annotation shows p_in and p_out
    """
    pos = nx.spring_layout(G, seed=layout_seed)

    # Node sizes by advertisementness
    ad = np.array([G.nodes[n]["advertisementness"] for n in G.nodes()])
    node_sizes = 200 + 1400 * ad

    # Colors: community 0 -> grey, community 1 -> green
    color_map = [
        "#bdbdbd" if G.nodes[n]["community"] == 0 else "#66c2a5"
        for n in G.nodes()
    ]

    plt.figure(figsize=(10, 7))

    # Draw edges
    nx.draw_networkx_edges(G, pos, alpha=0.35, width=1.0)

    # Draw nodes
    nx.draw_networkx_nodes(
        G, pos,
        node_color=color_map,
        node_size=node_sizes,
        alpha=0.9
    )

    # Node labels
    if with_labels:
        nx.draw_networkx_labels(G, pos, font_size=8)

    # Title
    plt.title(title)
    plt.axis("off")

    # ---- LEGEND (communities) ----
    legend_elements = [
        Patch(facecolor="#bdbdbd", edgecolor="black",
              label="Community 0 : Skaidrite Darius Building (Grey)"),
        Patch(facecolor="#66c2a5", edgecolor="black",
              label="Community 1 : Hanna Neumann Building(Green)")
    ]
   
    plt.legend(
    handles=legend_elements,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.12),
    ncol=2,
    frameon=True
)

    

    # ---- SBM PARAMETERS ANNOTATION ----
    plt.text(
        0.02, 0.02,
        "Edge probabilities:\n"
        "• Within building (p_in) = 0.2\n"
        "• Between buildings (p_out) = 0.05",
        transform=plt.gca().transAxes,
        fontsize=10,
        verticalalignment="bottom",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85)
    )

    plt.show()




# ============================================================
# STEP 2A: One diffusion simulation run (one random "future")
# ============================================================
def simulate_diffusion_one_run(
    G,
    seeds,
    days=30,
    seed=123
):
  
    rng = np.random.default_rng(seed)

    nodes = list(G.nodes())

    weights = np.array([G.nodes[i]["advertisementness"] for i in nodes], dtype=float)
    total = weights.sum()

    if total <= 0:
        probs = np.ones(len(nodes), dtype=float) / len(nodes)
    else:
        probs = weights / total

    aware = set(seeds)
    aware_counts = [len(aware)]

    for _ in range(days):
        active = int(rng.choice(nodes, p=probs))
        if active in aware:
            aware.update(G.neighbors(active))
        aware_counts.append(len(aware))

    return aware_counts


# ============================================================
# STEP 2B: Monte Carlo evaluation (average performance)
# ============================================================
def monte_carlo_score(
    G,
    seeds,
    days=30,
    mc_runs=200,
    base_seed=10000
):
   
    auc_sum = 0.0
    final_sum = 0.0

    for r in range(mc_runs):
        run_seed = base_seed + r
        counts = simulate_diffusion_one_run(G, seeds, days=days, seed=run_seed)

        auc_sum += sum(counts)
        final_sum += counts[-1]

    expected_auc = auc_sum / mc_runs
    expected_final = final_sum / mc_runs

    return expected_auc, expected_final



# ============================================================
# STEP 2D (NEW): RIS / RR-sets for your diffusion model
# ============================================================

def _active_probs_from_advertisementness(G):

    nodes = list(G.nodes())
    weights = np.array([G.nodes[i]["advertisementness"] for i in nodes], dtype=float)
    s = weights.sum()
    probs = weights / s if s > 0 else np.ones(len(nodes), dtype=float) / len(nodes)
    return nodes, probs


def sample_active_sequence(G, days=30, seed=0):
    
    rng = np.random.default_rng(seed)
    nodes, probs = _active_probs_from_advertisementness(G)
    return [int(rng.choice(nodes, p=probs)) for _ in range(days)]


def rr_set_for_sequence(G, active_seq, target):
   
    R = {target}
    for a in reversed(active_seq):
        # If a could have informed someone in R on that day, then a is useful
        for nbr in G.neighbors(a):
            if nbr in R:
                R.add(a)
                break
    return R


def ris_seed_selection(G, k=4, days=30, rr_samples=2000, base_seed=55555):
    
    rng = np.random.default_rng(base_seed)
    all_nodes = list(G.nodes())

    rr_sets = []
    for j in range(rr_samples):
        target = int(rng.choice(all_nodes))                 # uniformly random target
        seq = sample_active_sequence(G, days=days, seed=base_seed + j + 10_000)
        rr_sets.append(rr_set_for_sequence(G, seq, target))

    # --- greedy max coverage ---
    uncovered = set(range(len(rr_sets)))
    selected = []

    # Precompute node -> RR-set indices it appears in
    node_to_sets = {}
    for idx, R in enumerate(rr_sets):
        for v in R:
            node_to_sets.setdefault(v, set()).add(idx)

    for _ in range(k):
        best_node = None
        best_gain = -1

        for v, covered in node_to_sets.items():
            if v in selected:
                continue
            gain = len(uncovered.intersection(covered))
            if gain > best_gain:
                best_gain = gain
                best_node = v

        if best_node is None:
            break

        selected.append(best_node)
        uncovered -= node_to_sets[best_node]

    return selected

 # --- RIS shortlist function ---

def ris_shortlist_candidates(G, days=30, rr_samples=3000, base_seed=55555, top_L=15):
    
    rng = np.random.default_rng(base_seed)
    all_nodes = list(G.nodes())

    freq = {v: 0 for v in all_nodes}

    for j in range(rr_samples):
        target = int(rng.choice(all_nodes))                 # uniformly random target
        seq = sample_active_sequence(G, days=days, seed=base_seed + j + 10_000)
        R = rr_set_for_sequence(G, seq, target)
        for v in R:
            freq[v] += 1

    ranked = sorted(freq.keys(), key=lambda v: freq[v], reverse=True)
    return ranked[:top_L]



def greedy_monte_carlo_seed_selection_restricted(
    G,
    candidates,
    k=4,
    days=30,
    mc_runs=1000,
    base_seed=60000
):
    """
    Greedy Monte Carlo seed selection restricted to 'candidates' list.
    Same objective (AUC), but only searches inside the shortlist.
    """
    selected = []

    for step in range(k):
        best_node = None
        best_auc = -1.0

        for v in candidates:
            if v in selected:
                continue

            trial = selected + [v]

            auc, _ = monte_carlo_score(
                G,
                trial,
                days=days,
                mc_runs=mc_runs,
                base_seed=base_seed + 100000 * step
            )

            if auc > best_auc:
                best_auc = auc
                best_node = v

        selected.append(best_node)

    return selected


 # hybrid + balance
def hybrid_balanced_ris_greedy(
    G,
    shortlist,
    k=4,
    days=30,
    mc_runs=1000,
    base_seed=70000
):
    """
    Balanced Hybrid:
      - Use RIS shortlist
      - Pick k/2 seeds from each community using Greedy MC (AUC)
    """
    assert k % 2 == 0, "k must be even for balanced selection"

    # Split shortlist by community
    comm0 = [v for v in shortlist if G.nodes[v]["community"] == 0]
    comm1 = [v for v in shortlist if G.nodes[v]["community"] == 1]

    k_half = k // 2

    # Greedy MC inside each community
    seeds0 = greedy_monte_carlo_seed_selection_restricted(
        G,
        candidates=comm0,
        k=k_half,
        days=days,
        mc_runs=mc_runs,
        base_seed=base_seed
    )

    seeds1 = greedy_monte_carlo_seed_selection_restricted(
        G,
        candidates=comm1,
        k=k_half,
        days=days,
        mc_runs=mc_runs,
        base_seed=base_seed + 12345
    )

    return seeds0 + seeds1





# ============================================================
# STEP 2C: Greedy Monte Carlo seed selection
# ============================================================
def greedy_monte_carlo_seed_selection(
    G,
    k=4,
    days=30,
    mc_runs=200,
    candidate_pool=20,
    base_seed=50000
):
   
    deg = dict(G.degree())

    ranked = sorted(
        G.nodes(),
        key=lambda i: G.nodes[i]["advertisementness"] * deg[i],
        reverse=True
    )

    candidates = ranked[:candidate_pool]
    selected = []

    for step in range(k):
        best_node = None
        best_auc = -1.0

        for v in candidates:
            if v in selected:
                continue

            trial = selected + [v]

            auc, _ = monte_carlo_score(
                G,
                trial,
                days=days,
                mc_runs=mc_runs,
                base_seed=base_seed + 100000 * step
            )

            if auc > best_auc:
                best_auc = auc
                best_node = v

        selected.append(best_node)

    return selected


# ============================================================
# BASELINE D: Balanced (ad × degree) across both communities
# ============================================================
def baseline_d_balanced_ad_degree(G, k=4):
    """
    Baseline D:
      - Force selecting seeds from BOTH communities (balanced).
      - Score within each community by (advertisementness × degree).
      - For k=4: pick 2 from community 0 and 2 from community 1.

    If k is odd, it splits as evenly as possible (k0 = k//2, k1 = k-k0).
    """
    deg = dict(G.degree())

    comm0 = [i for i, d in G.nodes(data=True) if d["community"] == 0]
    comm1 = [i for i, d in G.nodes(data=True) if d["community"] == 1]

    comm0_sorted = sorted(
        comm0,
        key=lambda i: G.nodes[i]["advertisementness"] * deg[i],
        reverse=True
    )
    comm1_sorted = sorted(
        comm1,
        key=lambda i: G.nodes[i]["advertisementness"] * deg[i],
        reverse=True
    )

    k0 = k // 2
    k1 = k - k0

    seeds = comm0_sorted[:k0] + comm1_sorted[:k1]
    return seeds


# ============================================================
# Helper: Print baseline performance
# ============================================================
def print_baseline(name, G, seedset, days=30, mc_runs=500, base_seed=80000):
    auc, fin = monte_carlo_score(G, seedset, days=days, mc_runs=mc_runs, base_seed=base_seed)
    print(f"\n{name}")
    print("Seeds:", seedset)
    print("Buildings:", [G.nodes[s]["building"] for s in seedset])
    print("Communities:", [G.nodes[s]["community"] for s in seedset])
    print("Expected AUC:", round(auc, 2))
    print("Expected aware at day 30:", round(fin, 2), "out of", G.number_of_nodes())



# ============================================================
# STEP 3 (HuggingFace SLM): generate persuasive message per node
# ============================================================


from transformers import pipeline, set_seed as hf_set_seed
import torch

# 1. Load DistilGPT2 (The "Classic" SLM)
distil_gen = pipeline("text-generation", model="distilgpt2", device=-1)

# 2. Load Phi-3-mini (The "Modern" SLM)
phi3_gen = pipeline(
    "text-generation", 
    model="microsoft/Phi-3-mini-4k-instruct", 
    trust_remote_code=True,            # <--- Moved out of model_kwargs
    model_kwargs={
        "torch_dtype": "auto",         # Keeps it efficient
    },
    device_map="auto"                  # Uses GPU if available, else CPU
)

def compare_slm_messages(G, node_id):
    features = ["smooth ink flow", "comfortable grip", "smudge-resistant ink"]
    feature = features[node_id % len(features)]
    
    # --- DISTILGPT2 GENERATION ---
    prompt_distil = f"I really recommend this pen for our PhD thesis notes because it has a {feature}."
    raw_distil = distil_gen(prompt_distil, max_new_tokens=40, repetition_penalty=1.2, pad_token_id=50256)[0]["generated_text"]
    
    # --- PHI-3 GENERATION (Using Chat Format) ---
    messages = [
        {"role": "system", "content": "You are a PhD student. Write a short, 2-sentence recommendation for a pen."},
        {"role": "user", "content": f"Recommend a pen specifically mentioning its {feature}."}
    ]
    
    # Phi-3 is much better at following the "2-sentence" rule naturally
    raw_phi3 = phi3_gen(messages, max_new_tokens=60, clean_up_tokenization_spaces=True)
    message_phi3 = raw_phi3[0]['generated_text'][-1]['content']

    return raw_distil, message_phi3


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":

    # -----------------------------
    # 1) Build graph and attributes
    # -----------------------------
    G = generate_sbm_graph(seed=42)
    G = assign_advertisementness_long_tail(G, seed=42)
    
# --- VISUALIZE SBM GRAPH ---
    plot_sbm_graph(G)


    # -----------------------------
    # 2) Sanity checks
    # -----------------------------
    n1 = sum(1 for _, d in G.nodes(data=True) if d["community"] == 0)
    n2 = sum(1 for _, d in G.nodes(data=True) if d["community"] == 1)
    min_deg = min(dict(G.degree()).values())
    ad_vals = [d["advertisementness"] for _, d in G.nodes(data=True)]

    print("Graph summary:")
    print("Nodes:", G.number_of_nodes(), "| Edges:", G.number_of_edges())
    print("Community sizes:", n1, n2)
    print("Min degree (should be >=1):", min_deg)
    print("Advertisementness range:", (min(ad_vals), max(ad_vals)))

    # -----------------------------
    # 3) Select k=4 seeds using Greedy Monte Carlo
    # -----------------------------
    k = 4
    days = 30

    seeds_greedy = greedy_monte_carlo_seed_selection(
        G,
        k=k,
        days=days,
        mc_runs=200,       # reduce if slow
        candidate_pool=20
    )

    print("\nSelected seeds (Greedy Monte Carlo):", seeds_greedy)
    print("Seed buildings:", [G.nodes[s]["building"] for s in seeds_greedy])
    print("Seed communities:", [G.nodes[s]["community"] for s in seeds_greedy])
    print("Seed ad values:", [round(G.nodes[s]["advertisementness"], 4) for s in seeds_greedy])
    print("Seed degrees:", [dict(G.degree())[s] for s in seeds_greedy])

    # Evaluate greedy seedset
    expected_auc, expected_final = monte_carlo_score(
        G,
        seeds_greedy,
        days=days,
        mc_runs=500,
        base_seed=70000
    )

    print("\nMonte Carlo evaluation of selected seeds (Greedy MC):")
    print("Expected AUC (higher = faster early spread):", round(expected_auc, 2))
    print("Expected aware at day 30:", round(expected_final, 2), "out of", G.number_of_nodes())


    # -----------------------------
    # 3B) Select k=4 seeds using RIS (RR-sets)  [NEW]
    # -----------------------------
    seeds_ris = ris_seed_selection(
        G,
        k=k,
        days=days,
        rr_samples=2000,   
        base_seed=55555
    )

    print("\nSelected seeds (RIS / RR-sets):", seeds_ris)
    print("Seed buildings:", [G.nodes[s]["building"] for s in seeds_ris])
    print("Seed communities:", [G.nodes[s]["community"] for s in seeds_ris])
    print("Seed ad values:", [round(G.nodes[s]["advertisementness"], 4) for s in seeds_ris])
    print("Seed degrees:", [dict(G.degree())[s] for s in seeds_ris])

    # Evaluate RIS seedset using SAME Monte Carlo evaluator (fair comparison)
    auc_ris, fin_ris = monte_carlo_score(
        G,
        seeds_ris,
        days=days,
        mc_runs=500,
        base_seed=90000
    )

    print("\nMonte Carlo evaluation of selected seeds (RIS):")
    print("Expected AUC (higher = faster early spread):", round(auc_ris, 2))
    print("Expected aware at day 30:", round(fin_ris, 2), "out of", G.number_of_nodes())
    
    
    
    
    # -----------------------------
    # 3C) HYBRID: RIS shortlist -> Greedy MC on shortlist  [NEW]
    # -----------------------------
    top_L = 15

    shortlist = ris_shortlist_candidates(
        G,
        days=days,
        rr_samples=3000,  
        base_seed=55555,
        top_L=top_L
    )

    print("\nRIS shortlist (top L candidates):", shortlist)

    seeds_hybrid = greedy_monte_carlo_seed_selection_restricted(
        G,
        candidates=shortlist,
        k=k,
        days=days,
        mc_runs=1000,      # higher MC runs because shortlist is small
        base_seed=60000
    )

    print("\nSelected seeds (HYBRID: RIS shortlist -> Greedy MC):", seeds_hybrid)
    print("Seed buildings:", [G.nodes[s]["building"] for s in seeds_hybrid])
    print("Seed communities:", [G.nodes[s]["community"] for s in seeds_hybrid])
    print("Seed ad values:", [round(G.nodes[s]["advertisementness"], 4) for s in seeds_hybrid])
    print("Seed degrees:", [dict(G.degree())[s] for s in seeds_hybrid])

    auc_hybrid, fin_hybrid = monte_carlo_score(
        G,
        seeds_hybrid,
        days=days,
        mc_runs=500,
        base_seed=95000
    )

    print("\nMonte Carlo evaluation of selected seeds (HYBRID):")
    print("Expected AUC (higher = faster early spread):", round(auc_hybrid, 2))
    print("Expected aware at day 30:", round(fin_hybrid, 2), "out of", G.number_of_nodes())



    # -----------------------------
    # 3D) HYBRID (RIS shortlist -> Greedy MC, BALANCED 2+2)
    # -----------------------------
    seeds_hybrid_balanced = hybrid_balanced_ris_greedy(
        G,
        shortlist=shortlist,
        k=k,
        days=days,
        mc_runs=1000,
        base_seed=80000
    )

    print("\nSelected seeds (HYBRID BALANCED: RIS -> Greedy MC):", seeds_hybrid_balanced)
    print("Seed buildings:", [G.nodes[s]["building"] for s in seeds_hybrid_balanced])
    print("Seed communities:", [G.nodes[s]["community"] for s in seeds_hybrid_balanced])
    print("Seed ad values:", [round(G.nodes[s]["advertisementness"], 4) for s in seeds_hybrid_balanced])
    print("Seed degrees:", [dict(G.degree())[s] for s in seeds_hybrid_balanced])

    auc_hybrid_bal, fin_hybrid_bal = monte_carlo_score(
        G,
        seeds_hybrid_balanced,
        days=days,
        mc_runs=500,
        base_seed=88000
    )

    print("\nMonte Carlo evaluation of selected seeds (HYBRID BALANCED):")
    print("Expected AUC (higher = faster early spread):", round(auc_hybrid_bal, 2))
    print("Expected aware at day 30:", round(fin_hybrid_bal, 2), "out of", G.number_of_nodes())




# -----------------------------
    # 4) Baselines A, B, C, D
    # -----------------------------
    deg = dict(G.degree())

    baseline_a = sorted(G.nodes(), key=lambda i: G.nodes[i]["advertisementness"], reverse=True)[:k]
    baseline_b = sorted(G.nodes(), key=lambda i: deg[i], reverse=True)[:k]
    baseline_c = sorted(G.nodes(), key=lambda i: G.nodes[i]["advertisementness"] * deg[i], reverse=True)[:k]
    baseline_d = baseline_d_balanced_ad_degree(G, k=k)

    print_baseline("Baseline A: Top advertisementness", G, baseline_a, days=days, mc_runs=500, base_seed=80000)
    print_baseline("Baseline B: Top degree", G, baseline_b, days=days, mc_runs=500, base_seed=81000)
    print_baseline("Baseline C: Top (advertisementness × degree)", G, baseline_c, days=days, mc_runs=500, base_seed=82000)
    print_baseline("Baseline D: Balanced (advertisementness × degree) across communities", G, baseline_d, days=days, mc_runs=500, base_seed=83000)

    # -----------------------------
    # 5) STEP 3: SLM Comparison
    # -----------------------------
   
    chosen_node = seeds_hybrid[0] 
    
    distil_msg, phi3_msg = compare_slm_messages(G, chosen_node)

    print("\n" + "="*50)
    print(f"SLM COMPARISON FOR STUDENT {chosen_node}")
    print(f"Building: {G.nodes[chosen_node]['building']}")
    print("="*50)
    print(f"OLD MODEL (distilgpt2):\n\"{distil_msg}\"")
    print("-" * 50)
    print(f"NEW MODEL (Phi-3-Mini):\n\"{phi3_msg}\"")
    print("="*50)
