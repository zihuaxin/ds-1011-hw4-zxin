
for lr in 5e-5 1e-4 5e-4 1e-3; do
  python train_t5.py \
    --finetune \
    --max_n_epochs 15 \
    --learning_rate $lr \
    --batch_size 4 \
    --test_batch_size 8 \
    --patience_epochs 3 \
    --full_eval_every_n_epochs 3 \
    --experiment_name "lr_test_${lr}" \
    --use_wandb
done
