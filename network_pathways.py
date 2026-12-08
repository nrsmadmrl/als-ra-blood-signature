"""Shared ALS+RA+SLE genes -> STRING PPI network (hub genes) + Enrichr pathway enrichment (KEGG, Reactome).
Usage: python3 -I network_pathways.py <studies.pkl> <out_prefix>
Needs internet access to string-db.org and maayanlab.cloud.
"""
import sys, pickle, json, time, urllib.request, urllib.parse
import numpy as np
import networkx as nx
from scipy import stats
from statsmodels.stats.multitest import multipletests

studies = pickle.load(open(sys.argv[1], "rb"))
out = sys.argv[2]
genes = np.array(next(iter(studies.values()))[0].index)
Z = {}
for gse, (df, y, task) in studies.items():
    if task not in ("ALS", "RA", "SLE"): continue
    X = df.T.values
    c = X[y == 0]
    Z.setdefault(task, [[], []]); Z[task][0].append((X - c.mean(0)) / np.maximum(c.std(0), 0.1)); Z[task][1].append(y)
T, Q = {}, {}
for n, (zs, ys) in Z.items():
    X, y = np.concatenate(zs), np.concatenate(ys)
    t, p = stats.ttest_ind(X[y == 1], X[y == 0], equal_var=False)
    T[n], Q[n] = np.nan_to_num(t), multipletests(np.nan_to_num(p, nan=1), method="fdr_bh")[1]
sig = lambda n, s: (Q[n] < 0.05) & (np.sign(T[n]) == s)
up = sig("ALS", 1) & sig("RA", 1) & sig("SLE", 1)
dn = sig("ALS", -1) & sig("RA", -1) & sig("SLE", -1)
score = np.where(up | dn, np.min([np.abs(T[n]) for n in T], axis=0), 0)
order = np.argsort(-score)
shared = [genes[i] for i in order if score[i] > 0]
up_g, dn_g = [g for g in shared if up[genes.tolist().index(g)]], [g for g in shared if dn[genes.tolist().index(g)]]
print(f"shared: {len(shared)} (up {len(up_g)}, down {len(dn_g)})")
json.dump({"up": up_g, "down": dn_g}, open(f"{out}_shared_genes.json", "w"))

UA = {"User-Agent": "course-project-analysis"}
def post(url, data):
    req = urllib.request.Request(url, data=urllib.parse.urlencode(data).encode(), headers=UA)
    return urllib.request.urlopen(req, timeout=120).read().decode()

# ---------- STRING PPI on top 300 shared genes ----------
top = shared[:300]
net = json.loads(post("https://string-db.org/api/json/network",
                      {"identifiers": "\r".join(top), "species": 9606, "required_score": 700, "caller_identity": "course_project"}))
G = nx.Graph()
G.add_nodes_from(top)
for e in net:
    G.add_edge(e["preferredName_A"], e["preferredName_B"], w=e["score"])
enr = json.loads(post("https://string-db.org/api/json/ppi_enrichment",
                      {"identifiers": "\r".join(top), "species": 9606, "required_score": 700, "caller_identity": "course_project"}))
deg = sorted(G.degree, key=lambda x: -x[1])
comp = max(nx.connected_components(G), key=len) if G.number_of_edges() else set()
print(f"\nSTRING (score>=0.7) on top-300 shared genes: nodes with edges={sum(1 for _, d in G.degree if d > 0)}, edges={G.number_of_edges()}, largest component={len(comp)}")
print(f"PPI enrichment p-value (more interactions than expected): {enr[0].get('p_value')}  expected edges={enr[0].get('expected_number_of_edges')}")
bc = nx.betweenness_centrality(G)
print("hub genes (degree, betweenness):", ", ".join(f"{g}({d},{bc[g]:.3f})" for g, d in deg[:15]))
json.dump({"edges": [[a, b, d["w"]] for a, b, d in G.edges(data=True)], "degree": deg, "ppi_enrichment": enr},
          open(f"{out}_ppi.json", "w"))

# ---------- Enrichr ----------
def enrichr(gene_list, lib):
    import requests
    r = requests.post("https://maayanlab.cloud/Enrichr/addList", headers=UA, timeout=120,
                      files={"list": (None, "\n".join(gene_list)), "description": (None, "shared")}).json()
    time.sleep(1)
    q = urllib.parse.urlencode({"userListId": r["userListId"], "backgroundType": lib})
    res = json.loads(urllib.request.urlopen(urllib.request.Request(f"https://maayanlab.cloud/Enrichr/enrich?{q}", headers=UA), timeout=120).read().decode())[lib]
    # [rank, term, p, z, combined, genes, adj_p, ...]
    return [(x[1], x[2], x[6], len(x[5]), x[5]) for x in res]
enrich = {}
for label, gl in (("UP", up_g), ("DOWN", dn_g)):
    for lib in ("KEGG_2021_Human", "Reactome_Pathways_2024"):
        res = enrichr(gl, lib)
        enrich[f"{label}|{lib}"] = res[:30]
        sig_terms = [r for r in res if r[2] < 0.05]
        print(f"\n{label} genes - {lib}: {len(sig_terms)} terms adj.p<0.05. Top 8:")
        for term, p, q, k, g in res[:8]:
            print(f"   {term[:70]:<70} adj.p={q:.2e} n={k}")
json.dump(enrich, open(f"{out}_enrichment.json", "w"), default=str)
