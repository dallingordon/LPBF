#!/bin/bash -l
#$ -P nsf-energize
#$ -l h_rt=4:00:00
#$ -N lpbf_dl
#$ -j y
cd /projectnb/nsf-energize/dgordon/Projects/LPBF
wget --progress=dot:giga -O V14_FEMData__Testing.zip "https://radar.kit.edu/radar-backend/archives/pmem1cb9gu1ck8xz/retrieveFile/abraqb435kvcw3e2"
ls -l V14_FEMData__Testing.zip
