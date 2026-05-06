## Running the code

```bash
cd /home/zjx/spike-attractor/submission_core_code
python train.py \
  --dataset PubMed \
  --data_path /data/zjx/esa \
  --device cuda:0 \
  --epochs 200 \
  --hidden_dim 64 \
  --time_steps 16 \
  --dt 1.0 \
  --tau 2.0 \
  --alpha 2.0 \
  --lr 0.002 \
  --weight_decay 0.001 \
  --dropout 0.4 \
  --hidden_dropout 0.1 \
  --use_I2 1 \
  --energy_mode continuous \
  --use_external 1 \
  --use_internal 1 \
  --use_attention 1 \
  --use_hopfield 1 \
  --forward_threshold hard \
  --use_checkpoint 0 \
  --use_hidden_spike 1 \
  --seed 6 \
  --output_dir ./runs/pubmed_seed6
```

## PubMed example

The command above uses the PubMed hyperparameter setting adopted in our best
PubMed training runs:

- `hidden_dim=64`
- `time_steps=8`
- `dt=1.0`
- `tau=2.0`
- `alpha=2.0`
- `epochs=200`
- `lr=0.002`
- `weight_decay=0.001`
- `dropout=0.4`
- `hidden_dropout=0.1`
- `forward_threshold=hard`
- `use_I2=1`
- `use_hidden_spike=1`
- `use_checkpoint=0`

## Outputs

After training, the specified `output_dir` will contain:

- `best_model.pt`
- `summary.json`

## Supported datasets

- `Cora`
- `CiteSeer`
- `PubMed`
- `Photo`
- `Computers`
- `CS`
- `Physics`
- `arXiv`


