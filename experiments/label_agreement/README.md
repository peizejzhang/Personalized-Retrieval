# Controlled label agreement

[Results, figure and raw files](analysis/label_agreement/README.md) · [Main comparison](../../README.md)

This directory preserves the training pipeline from `experiment/label-agreement` at `fc2ba5b`. Run its commands from this directory so the jobs load the matching configuration, Python modules and cache. The cluster scripts target UofT CS Slurm.

```bash
cd experiments/label_agreement
bash slurm/setup_env.sh
mkdir -p logs
sbatch slurm/prep.sbatch configs/contested.json
```

Wait for the preparation job to print `PREP OK`. Then follow the [training and plotting steps](analysis/label_agreement/README.md#reproduction). To plot the archived data without training, install pandas and matplotlib and run the following from this directory.

```bash
python scripts/agreement_plot.py analysis/label_agreement/curve.csv fig_curve.pdf --methods ../../analysis/gradient_100_109_seed0/scores.csv
```
