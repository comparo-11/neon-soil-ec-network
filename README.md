# A network-based investigation of relationships between environmental variables and soil microbial functional composition across and within sites

Code to reproduce the figures, tables, and numbers of the paper. The input data are archived on Zenodo: [10.5281/zenodo.25711021](https://doi.org/10.5281/zenodo.25711021).

The analysis asks how the enzyme (EC number) composition of soil metagenomes varies across the sites of the National Ecological Observatory Network (NEON), and which environmental variables that variation follows:

1. The EC counts of 364 samples are CLR-transformed, and distances are taken over the 10 leading principal components.
2. Samples are linked in a mutual k-nearest-neighbour network (k = 9), and DPClusO finds overlapping clusters in it.
3. Permutation tests ask whether the clusters are more homogeneous in an environmental variable than expected, across all samples (L1) and within sites (L2).

## Reproducing the results

Python 3.11 is required. The code was tested on Linux.

The input data are not included in the GitHub repository. Download them from [Zenodo](https://doi.org/10.5281/zenodo.25711021) and place the `data/` folder in the root of this repository.

```bash
./setup.sh                    # create .venv and install the pinned packages
./run.sh                      # run every computation (about 1 minute)
.venv/bin/jupyter lab         # open the notebooks and run them in any order
```

| Notebook | Shows |
| --- | --- |
| `notebooks/figures/cluster_network_homogeneity.ipynb` | Network of clusters, coloured by soil pH and by the effect size of three variables |
| `notebooks/figures/ses_dotplot.ipynb` | Effect size of every variable at L1 and L2 |
| `notebooks/figures/predictor_correlation_heatmap.ipynb` | Correlations between the environmental variables |
| `notebooks/tables/composition_null.ipynb` | Homogeneity of the clusters under L1 and L2 |
| `notebooks/tables/predictor_icc.ipynb` | Share of the variance of each variable that lies between sites and domains |
| `notebooks/tables/sup_site_year_null.ipynb` | L2 against L2y for k = 5, 9, and 15, and the collection dates of every site |

The figures (PDF) and tables (CSV) are written to `results/figures/<notebook>/` and `results/tables/<notebook>/`.

## Contents

| Path | Contents |
| --- | --- |
| `data/` | Input tables (Zenodo only); `data/README.md` describes every column |
| `config.yaml` | Settings: variables, preprocessing, network, clusters, and permutation tests |
| `scripts/` | One script per computation, in the order of `run.sh` |
| `src/ec_network/` | Functions shared by the scripts and notebooks |
| `notebooks/` | Figures and tables, drawn from the output of the scripts |
| `results/` | Created by `run.sh` and the notebooks |

The scripts write their tables to:

| Path | Contents |
| --- | --- |
| `results/ec_composition/<script>/tables/` | CLR transform, PCA, and distance matrices |
| `results/dpcluso/<run_id>/<script>/tables/` | Clusters and permutation tests; `run_id` names the settings, for example `pca10_k9_din0.5_cpin0.5_min3` for the main result |

The settings are in `config.yaml`. The scripts of the clusters and permutation tests also take `--k`, which `run.sh` uses for k = 5 and 15.

## How the samples were selected

The repository starts from the selected samples. They were chosen from 785 mineral-horizon samples collected in 2017-2020:

- the number of quality-filtered reads lies between the 10th and 95th percentiles,
- the sample has EC counts (samples whose annotation failed quality control at NMDC have none), and
- it is the newest remaining sample of its plot.

`data/sample_selection.csv` lists all 785 samples with the reason each one was left out.

## Citation

<!-- TBC  -->

## License

- Code: [MIT](LICENSE)
- Data: see `data/LICENSE` in the Zenodo archive
