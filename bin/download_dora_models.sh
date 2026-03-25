#!/bin/bash

cd $(dirname $0)/..
mkdir -p models
curl -L https://github.com/facebookresearch/diplomacy_searchbot/releases/download/1.0/blueprint.pt -o blueprint.pt
curl -L https://github.com/facebookresearch/diplomacy_searchbot/releases/download/1.1/neurips21_dora_epoch006000.ckpt -o models/neurips21_dora_epoch006000.ckpt
curl -L https://github.com/facebookresearch/diplomacy_searchbot/releases/download/1.1/neurips21_dora_value_epoch006000.ckpt -o models/neurips21_dora_value_epoch006000.ckpt
curl -L https://github.com/facebookresearch/diplomacy_searchbot/releases/download/1.1/neurips21_human_dnvi_npu_epoch000500.ckpt -o models/neurips21_human_dnvi_npu_epoch000500.ckpt
curl -L https://github.com/facebookresearch/diplomacy_searchbot/releases/download/1.1/neurips21_human_dnvi_npu_value_epoch000500.ckpt -o models/neurips21_human_dnvi_npu_value_epoch000500.ckpt
curl -L https://github.com/facebookresearch/diplomacy_searchbot/releases/download/1.1/neurips21_supervised.ckpt -o models/neurips21_supervised.ckpt
curl -L https://github.com/facebookresearch/diplomacy_searchbot/releases/download/1.1/neurips21_fva_dora_epoch007000.ckpt -o models/neurips21_fva_dora_epoch007000.ckpt
curl -L https://github.com/facebookresearch/diplomacy_searchbot/releases/download/1.1/neurips21_fva_dora_value_epoch007000.ckpt -o models/neurips21_fva_dora_value_epoch007000.ckpt
curl -L https://github.com/facebookresearch/diplomacy_searchbot/releases/download/1.1/neurips21_supervised_heavy.ckpt -o models/neurips21_supervised_heavy.ckpt
