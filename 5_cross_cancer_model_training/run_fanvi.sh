#!/bin/bash

MAX_JOBS=24
declare -a ACTIVE_PIDS=()

run_job() {
    # Launch job in background and capture its Process ID (PID)
    nohup "$@" &
    ACTIVE_PIDS+=($!)
    
    # Manage the queue size
    while [ ${#ACTIVE_PIDS[@]} -ge $MAX_JOBS ]; do
        # Filter the array to keep only still-running PIDs
        local temp_pids=()
        for pid in "${ACTIVE_PIDS[@]}"; do
            if kill -0 "$pid" 2>/dev/null; then
                temp_pids+=("$pid")
            fi
        done
        ACTIVE_PIDS=("${temp_pids[@]}")
        
        # If we are still at or above capacity, pause briefly
        if [ ${#ACTIVE_PIDS[@]} -ge $MAX_JOBS ]; then
            sleep 2
        fi
    done
}


# Define the sets to iterate over
proportions=("0.1" "0.2" "0.3" "0.4" "0.5")
seeds=("0" "1" "2")

# Initialize the GPU counter to alternate 0 and 1 per set of 6 jobs
gpu_id=0

# Loop through each combination of proportion and seed
for prop in "${proportions[@]}"; do
    for seed in "${seeds[@]}"; do
        
        echo "=== Running job set for proportion: $prop, seed: $seed on GPU: $gpu_id ==="
        
        # 1. GIC
        run_job python run_fanvi_revision.py \
            --training_input "../data/revision_merged_no_BRCA_adata_generative${prop}_exact.h5ad" \
            --test_input '../data/merged_adata_labeled.h5ad' \
            --gene_filter_csv '../csv/degene_reactive_logFC0.3_not_including_one.csv' \
            --gene_column GIC_not_included \
            --cancer_types GIC \
            --output_csv "../csv/fanvi_logFC0.3_reactive_no_BRCA_GIC_not_included_gen${prop}_exact_arches_50epoch_seed${seed}.csv" \
            --use_arches --save_arches --gamma_values 2 3 4 5 6 --arches_epochs 50 \
            --gpu_id $gpu_id --seed $seed > "log_no_BRCA_no_GIC_gen${prop}_exact_logFC0.3_seed${seed}"

        # 2. HNSC
        run_job python run_fanvi_revision.py \
            --training_input "../data/revision_merged_no_BRCA_adata_generative${prop}_exact.h5ad" \
            --test_input '../data/merged_adata_labeled.h5ad' \
            --gene_filter_csv '../csv/degene_reactive_logFC0.3_not_including_one.csv' \
            --gene_column HNSC_not_included \
            --cancer_types HNSC \
            --output_csv "../csv/fanvi_logFC0.3_reactive_no_BRCA_HNSC_not_included_gen${prop}_exact_arches_50epoch_seed${seed}.csv" \
            --use_arches --save_arches --gamma_values 2 3 4 5 6 --arches_epochs 50 \
            --gpu_id $gpu_id --seed $seed > "log_no_BRCA_no_HNSC_gen${prop}_exact_logFC0.3_seed${seed}"

        # 3. NSCLC
        run_job python run_fanvi_revision.py \
            --training_input "../data/revision_merged_no_BRCA_adata_generative${prop}_exact.h5ad" \
            --test_input '../data/merged_adata_labeled.h5ad' \
            --gene_filter_csv '../csv/degene_reactive_logFC0.3_not_including_one.csv' \
            --gene_column NSCLC_not_included \
            --cancer_types NSCLC \
            --output_csv "../csv/fanvi_logFC0.3_reactive_no_BRCA_NSCLC_not_included_gen${prop}_exact_arches_50epoch_seed${seed}.csv" \
            --use_arches --save_arches --gamma_values 2 3 4 5 6 --arches_epochs 50 \
            --gpu_id $gpu_id --seed $seed > "log_no_BRCA_no_NSCLC_gen${prop}_exact_logFC0.3_seed${seed}"

        # 4. SKCM (Uses variation: no_BRCA_no_SKCM)
        run_job python run_fanvi_revision.py \
            --training_input "../data/revision_merged_no_BRCA_no_SKCM_adata_generative${prop}_exact.h5ad" \
            --test_input '../data/merged_adata_labeled.h5ad' \
            --gene_filter_csv '../csv/degene_reactive_logFC0.3_not_including_one.csv' \
            --gene_column SKCM_not_included \
            --cancer_types SKCM \
            --output_csv "../csv/fanvi_logFC0.3_reactive_no_BRCA_SKCM_not_included_gen${prop}_exact_arches_50epoch_seed${seed}.csv" \
            --use_arches --save_arches --gamma_values 2 3 4 5 6 --arches_epochs 50 \
            --gpu_id $gpu_id --seed $seed > "log_no_BRCA_no_SKCM_gen${prop}_exact_logFC0.3_seed${seed}"

        # 5. COAD (Uses variation: no_BRCA_no_COAD)
        run_job python run_fanvi_revision.py \
            --training_input "../data/revision_merged_no_BRCA_no_COAD_adata_generative${prop}_exact.h5ad" \
            --test_input '../data/merged_adata_labeled.h5ad' \
            --gene_filter_csv '../csv/degene_reactive_logFC0.3_not_including_one.csv' \
            --gene_column COAD_not_included \
            --cancer_types COAD \
            --output_csv "../csv/fanvi_logFC0.3_reactive_no_BRCA_COAD_not_included_gen${prop}_exact_arches_50epoch_seed${seed}.csv" \
            --use_arches --save_arches --gamma_values 2 3 4 5 6 --arches_epochs 50 \
            --gpu_id $gpu_id --seed $seed > "log_no_BRCA_no_COAD_gen${prop}_exact_logFC0.3_seed${seed}"

        # 6. READ (Uses variation: no_BRCA_no_READ)
        run_job python run_fanvi_revision.py \
            --training_input "../data/revision_merged_no_BRCA_no_READ_adata_generative${prop}_exact.h5ad" \
            --test_input '../data/merged_adata_labeled.h5ad' \
            --gene_filter_csv '../csv/degene_reactive_logFC0.3_not_including_one.csv' \
            --gene_column READ_not_included \
            --cancer_types READ \
            --output_csv "../csv/fanvi_logFC0.3_reactive_no_BRCA_READ_not_included_gen${prop}_exact_arches_50epoch_seed${seed}.csv" \
            --use_arches --save_arches --gamma_values 2 3 4 5 6 --arches_epochs 50 \
            --gpu_id $gpu_id --seed $seed > "log_no_BRCA_no_READ_gen${prop}_exact_logFC0.3_seed${seed}"

        # Cycle the GPU ID to the next number from 0 to 3
        ((gpu_id = (gpu_id + 1) % 4))

    done
done
