#!/usr/bin/env bash
set -e

echo "Creating data directories…"
mkdir -p data/pamap2 data/mhealth data/fitbit

echo "Downloading PAMAP2 dataset…"
wget -qO data/pamap2/PAMAP2_Dataset.zip \
  http://archive.ics.uci.edu/ml/machine-learning-databases/00231/PAMAP2_Dataset.zip
unzip -q data/pamap2/PAMAP2_Dataset.zip -d data/pamap2

echo "Downloading MHEALTH dataset…"
wget -qO data/mhealth/MHEALTHDATASET.zip \
  http://archive.ics.uci.edu/ml/machine-learning-databases/00319/MHEALTHDATASET.zip
unzip -q data/mhealth/MHEALTHDATASET.zip -d data/mhealth

echo "Fitbit data must be exported from your Fitbit account as CSV and placed in data/fitbit/"
echo "Done."
