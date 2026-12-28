#!/usr/bin/env bash
# Run every computation. Tables go to results/; the notebooks then draw the figures and format the tables.
set -euo pipefail
cd "$(dirname "$0")"

run() {
  echo "== $*"
  .venv/bin/python "scripts/$1.py" "${@:2}"
}

# Predictors
run predictor_correlation_heatmap
run predictor_icc

# EC composition and the distance matrix of the network
run clr_pca_ordination
run distance_matrix
run pca_subspace_knn_network

# Clusters and permutation tests: the main result (k = 9), then k = 5 and k = 15
for k in 9 5 15; do
  for step in build_cover cover_structure cluster_environment composition_null sup_site_year_null; do
    run "$step" --k "$k"
  done
done

# Cluster-level effect sizes of the main result
run cluster_network_homogeneity
