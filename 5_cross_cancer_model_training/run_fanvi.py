"""
FANVI Model Training and Evaluation Script

This script trains FANVI models with different gamma values and evaluates their performance
on cancer type-specific cross-validation.
"""

import os
import argparse
from pathlib import Path
from typing import Dict, List, Any
import numpy as np
import torch
import anndata as ad
import pandas as pd
import scanpy as sc
import scvi
from sklearn import metrics
import imblearn.metrics as ibmetrics
from turep import FANVI


def setup_environment(gpu_id: str = "0"):
    """Setup CUDA environment."""
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id


def load_data(training_input: str, test_input: str, gene_filter_csv: str = None, gene_column: str = 'gene') -> tuple[ad.AnnData, ad.AnnData]:
    """
    Load and preprocess training and test data.
    
    Parameters
    ----------
    training_input : str
        Path to training data h5ad file
    test_input : str  
        Path to test data h5ad file
    gene_filter_csv : str, optional
        Path to CSV file containing gene filter information
    gene_column : str
        Column name for gene identifiers in gene filter CSV
        
    Returns
    -------
    tuple[ad.AnnData, ad.AnnData]
        Training and test AnnData objects
    """
    adata_train = sc.read_h5ad(training_input)
    adata_test = sc.read_h5ad(test_input)
    adata_train.obs['expansion'] = np.where(adata_train.obs.clone_size>1, 'E','NE')
    adata_test.obs['expansion'] = np.where(adata_test.obs.clone_size>1, 'E','NE')
    
    # Apply gene filtering if specified
    if gene_filter_csv:
        gene_list = pd.read_csv(gene_filter_csv)
        gene_selected = gene_list[gene_column].dropna()
        adata_train = adata_train[:, adata_train.var_names.isin(gene_selected)].copy()
        adata_test = adata_test[:, adata_test.var_names.isin(gene_selected)].copy()
    
    return adata_train, adata_test


def compute_metrics(label_true: pd.Series, score_pred: pd.Series, label_pred: pd.Series, 
                   label_pos: str = 'reactive') -> Dict[str, float]:
    """
    Compute evaluation metrics for classification.
    
    Parameters
    ----------
    label_true : pd.Series
        True labels
    score_pred : pd.Series
        Prediction scores/probabilities
    label_pred : pd.Series
        Predicted labels
    label_pos : str
        Positive class label
        
    Returns
    -------
    Dict[str, float]
        Dictionary of computed metrics
    """
    return {
        'roc_auc': metrics.roc_auc_score(label_true, score_pred), 
        'average_precision': metrics.average_precision_score(label_true == label_pos, score_pred),
        'accuracy': metrics.accuracy_score(label_true, label_pred), 
        'sensitivity': ibmetrics.sensitivity_score(label_true, label_pred, pos_label=label_pos),
        'specificity': ibmetrics.specificity_score(label_true, label_pred, pos_label=label_pos),
        'geometric_mean': ibmetrics.geometric_mean_score(label_true, label_pred, pos_label=label_pos)
    }


def train_scvi_model(adata: ad.AnnData, cancer_test: str, training_input: str, gene_column: str, use_arches: bool = False,
                     n_latent: int = 30, n_epochs: int = 50, random_seed: int = 0, batch_key: str = 'cancer', save_dir: str = 'scvi_save') -> scvi.model.SCVI:
    """
    Train SCVI model for given cancer type.
    
    Parameters
    ----------
    adata : ad.AnnData
        Annotated data object
    cancer_test : str
        Cancer type being tested
    training_input : str
        Path to training data (used in save path naming)
    n_latent : int
        Number of latent dimensions
    n_epochs : int
        Number of training epochs
    batch_key : str
        Batch key for scVI model
    save_dir : str
        Directory to save models
        
    Returns
    -------
    scvi.model.SCVI
        Trained SCVI model
    """
    # Extract filename from training_input path for save path
    training_filename = Path(training_input).stem
    if not use_arches:
        save_path = Path(save_dir) / f'revision_scvi_tr_logFC0.3_{training_filename}_{gene_column}_{cancer_test}_{n_epochs}epoch_seed{random_seed}'
    else:
        save_path = Path(save_dir) / f'revision_scvi_tr_logFC0.3_{training_filename}_{gene_column}_{cancer_test}_{n_epochs}epoch_seed{random_seed}_noquery'
    if not save_path.exists():
        try:
            print(f"Training SCVI model for predicting cancer type: {cancer_test}")
            scvi.model.SCVI.setup_anndata(adata, labels_key='reactive', batch_key=batch_key)
            scvi_model = scvi.model.SCVI(adata, n_latent=n_latent, use_observed_lib_size=False)
            scvi_model.train(n_epochs)
            scvi_model.save(str(save_path), overwrite=True, save_anndata=True)
        except:
            print(f"Training SCVI model for predicting cancer type: {cancer_test}")
            scvi.model.SCVI.setup_anndata(adata, labels_key='reactive', batch_key=batch_key)
            scvi_model = scvi.model.SCVI(adata, n_latent=n_latent, use_observed_lib_size=False)
            scvi_model.train(n_epochs, plan_kwargs={"lr": 0.0001})
            scvi_model.save(str(save_path), overwrite=True, save_anndata=True)
    else:
        print(f"Loading existing SCVI model for predicting cancer type: {cancer_test}")
        scvi_model = scvi.model.SCVI.load(str(save_path), adata=adata)
    
    return scvi_model


def train_fanvi_models(scvi_model: scvi.model.SCVI, 
                       adata_query: ad.AnnData, 
                       label_true: pd.Series, 
                       training_input: str,
                       cancer_test: str, 
                       gene_column: str,
                       use_arches: bool = False,
                       save_arches: bool = False,
                       use_expansion: bool = False,
                       random_seed: int = 0,
                       gamma_values: List[int] = [2, 3, 4],
                       alpha_values: List[float] = [1.0, 1.0],
                       fanvi_epochs: List[int] = [10, 20, 30],
                       arches_epochs: int = 100) -> List[Dict[str, Any]]:
    """
    Train FANVI models with different gamma and alpha values and evaluate performance.
    
    Parameters
    ----------
    scvi_model : scvi.model.SCVI
        Pre-trained SCVI model
    adata_query : ad.AnnData
        Query data for prediction
    label_true : pd.Series
        True labels for evaluation
    training_input : str
        Path to training data (used in save path naming)
    cancer_test : str
        Cancer type being tested
    use_arches : bool, optional
        Whether to use ARCHES for domain adaptation (default: False)
    save_arches : bool, optional
        Whether to save ARCHES models (default: False)
    use_expansion : bool, optional
        Whether to use clonal expansion information during FANVI training (default: False)
    gamma_values : List[int]
        List of gamma values to test
    alpha_values : List[float]
        List of alpha values for class weighting (converted to tensor)
    fanvi_epochs : List[int]
        List of epoch numbers for evaluation
    arches_epochs : int
        epoch number for scArches training
        
    Returns
    -------
    List[Dict[str, Any]]
        List of metric dictionaries
    """
    metrics_list = []
    
    # Convert alpha_values to tensor
    alpha_tensor = torch.tensor(alpha_values, dtype=torch.float32)
    
    for gamma_i in gamma_values:
        if use_expansion:
            fanvi_model = FANVI.from_scvi_model(scvi_model, "unknown", expansion_key='expansion',
                                                focal_gamma=gamma_i, focal_alpha=alpha_tensor)
        else:
            fanvi_model = FANVI.from_scvi_model(scvi_model, "unknown", focal_gamma=gamma_i, focal_alpha=alpha_tensor)
        
        for epoch_idx, epoch_num in enumerate(fanvi_epochs, 1):
            fanvi_model.train(10, check_val_every_n_epoch=1)
            
            if not use_arches:
                # Make predictions
                label_pred = fanvi_model.predict(adata_query)
                score_pred = fanvi_model.predict(adata_query, soft=True).iloc[:, 1]
            else:
                try:
                    FANVI.prepare_query_anndata(adata_query, fanvi_model)
                    arches_model = FANVI.load_query_data(adata_query, fanvi_model)
                    arches_model.train(arches_epochs, plan_kwargs={"weight_decay": 0.0})
                except:
                    FANVI.prepare_query_anndata(adata_query, fanvi_model)
                    arches_model = FANVI.load_query_data(adata_query, fanvi_model)
                    arches_model.train(arches_epochs, plan_kwargs={"weight_decay": 0.0, "lr": 0.0001})
                label_pred = arches_model.predict(adata_query)
                score_pred = arches_model.predict(adata_query, soft=True).iloc[:,1]
                if save_arches:
                    # Save ARCHES model
                    # Extract filename from training_input path for save path
                    training_filename = Path(training_input).stem
                    if use_expansion:
                        arches_save_path = Path('scvi_save') / f'revision_fanvi_tr_arches_logFC0.3_{training_filename}_{cancer_test}_epoch{epoch_num}_gamma{gamma_i}_alpha{"_".join(map(str, alpha_values))}_expansion_{gene_column}_seed{random_seed}'
                    else:
                        arches_save_path = Path('scvi_save') / f'revision_fanvi_tr_arches_logFC0.3_{training_filename}_{cancer_test}_epoch{epoch_num}_gamma{gamma_i}_alpha{"_".join(map(str, alpha_values))}_{gene_column}_seed{random_seed}'
                    arches_model.save(str(arches_save_path), overwrite=True, save_anndata=True)
            
            # Compute metrics
            metrics_prediction = compute_metrics(label_true, score_pred, label_pred, 'reactive')
            metrics_prediction.update({
                'cancer': cancer_test,
                'fanvi_epoch': epoch_num,
                'gamma_focal': gamma_i,
                'alpha_focal': str(alpha_values),  # Store as string for CSV compatibility
                'use_arches': use_arches,  # Track whether ARCHES was used
                'use_expansion': use_expansion
            })
            metrics_list.append(metrics_prediction)
    
    return metrics_list


def run_cross_validation(adata_train: ad.AnnData, 
                         adata_test: ad.AnnData,
                        training_input: str,
                        gene_column: str,
                        use_arches: bool = False,
                        cancer_types: List[str] = None,
                        random_seed: int = 0,
                        scvi_config: Dict[str, Any] = None,
                        fanvi_config: Dict[str, Any] = None) -> pd.DataFrame:
    """
    Run cross-validation across cancer types.
    
    Parameters
    ----------
    adata_train : ad.AnnData
        Training data
    adata_test : ad.AnnData
        Test data
    training_input : str
        Path to training data (used in model naming)
    use_arches : bool, optional
        Whether to use ARCHES for domain adaptation (default: False)
    cancer_types : List[str], optional
        List of cancer types to test (default: all unique types)
    scvi_config : Dict[str, Any], optional
        SCVI configuration parameters
    fanvi_config : Dict[str, Any], optional
        FANVI configuration parameters
        
    Returns
    -------
    pd.DataFrame
        Results dataframe with metrics
    """
    if cancer_types is None:
        cancer_types = adata_train.obs.cancer.unique()
    
    if scvi_config is None:
        scvi_config = {'n_latent': 30, 'n_epochs': 50}
    
    if fanvi_config is None:
        fanvi_config = {'gamma_values': [2, 3, 4], 'alpha_values': [1.0, 1.0], 'fanvi_epochs': [10, 20, 30], 'save_arches': False}
    
    metrics_list = []
    
    for cancer_test_i in cancer_types:
        print(f"Processing cancer type: {cancer_test_i}")
        
        # Prepare data
        adata_ref = adata_train[adata_train.obs.cancer != cancer_test_i].copy()
        adata_ref.obs['label_save'] = adata_ref.obs.reactive.copy()
        
        adata_query = adata_test[adata_test.obs.cancer == cancer_test_i].copy()
        if cancer_test_i == 'GIC':
            adata_query.X = np.round(adata_query.X / 100)
        adata_query.obs['label_save'] = adata_query.obs.reactive.copy()
        label_true = adata_query.obs['reactive']
        adata_query.obs['reactive'] = 'unknown'  # Set label to unknown
        
        # Combine data
        adata = ad.concat([adata_ref, adata_query])
        
        # Train SCVI model
        if not use_arches:
            scvi_model = train_scvi_model(adata, cancer_test_i, training_input, gene_column, random_seed=random_seed, **scvi_config)
        else:
            scvi_model = train_scvi_model(adata_ref, cancer_test_i, training_input, gene_column, use_arches=True, random_seed=random_seed, **scvi_config)
        
        # Train FANVI models and collect metrics
        cancer_metrics = train_fanvi_models(
            scvi_model, adata_query, label_true, training_input, cancer_test_i, gene_column, use_arches=use_arches, random_seed=random_seed, **fanvi_config
        )
        metrics_list.extend(cancer_metrics)
    
    return pd.DataFrame(metrics_list)


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description='FANVI Model Training and Evaluation')
    parser.add_argument('--training_input', type=str, required=True,
                       help='Path to training data h5ad file')
    parser.add_argument('--test_input', type=str, 
                       default='data/merged_adata_esmc_labeled.h5ad',
                       help='Path to test data h5ad file')
    parser.add_argument('--gene_filter_csv', type=str,
                       default='csv/degene_reactive.csv',
                       help='Path to gene filter CSV file')
    parser.add_argument('--gene_column', type=str,
                       default='gene',
                       help='Column name for gene identifiers in gene filter CSV')
    parser.add_argument('--output_csv', type=str, 
                       default='csv/fanvi_results.csv',
                       help='Output CSV file path')
    parser.add_argument('--use_arches', action='store_true',
                       help='Use ARCHES model instead of SCVI')
    parser.add_argument('--gpu_id', type=str, default="1",
                       help='GPU ID to use')
    parser.add_argument('--cancer_types', nargs='+', default=None,
                       help='Specific cancer types to test (default: all)')
    parser.add_argument('--scvi_epochs', type=int, default=50,
                       help='Number of SCVI training epochs')
    parser.add_argument('--arches_epochs', type=int, default=100,
                       help='Number of scArches training epochs')
    parser.add_argument('--scvi_latent', type=int, default=30,
                       help='Number of SCVI latent dimensions')
    parser.add_argument('--batch_key', type=str, default='cancer',
                       help='Batch key for scVI model')
    parser.add_argument('--gamma_values', nargs='+', type=int, default=[2, 3, 4, 5, 6],
                       help='Gamma values for focal loss')
    parser.add_argument('--alpha_values', nargs='+', type=float, default=[1.0, 1.0],
                       help='Alpha values for focal loss (class weights as list, e.g., 1.0 2.0)')
    parser.add_argument('--use_expansion', action='store_true',
                       help='Use clonal expansion information during FANVI training')
    parser.add_argument('--save_arches', action='store_true',
                       help='Save ARCHES models during training')
    parser.add_argument('--seed', type=int, default=0,
                       help='Random seed')
    
    args = parser.parse_args()
    
    # Setup environment
    setup_environment(args.gpu_id)
    
    # Load data
    print("Loading data...")
    adata_train, adata_test = load_data(
        args.training_input, 
        args.test_input, 
        args.gene_filter_csv,
        args.gene_column
    )
    
    # Configure models
    scvi_config = {
        'n_latent': args.scvi_latent,
        'n_epochs': args.scvi_epochs,
        'batch_key': args.batch_key
    }
    
    fanvi_config = {
        'gamma_values': args.gamma_values,
        'alpha_values': args.alpha_values,
        'fanvi_epochs': [10, 20, 30, 40, 50],
        'arches_epochs': args.arches_epochs,
        'save_arches': args.save_arches,
        'use_expansion': args.use_expansion
    }

    np.random.seed(args.seed)
    scvi.settings.seed = args.seed

    print(args.cancer_types)
    
    # Run cross-validation
    print("Starting cross-validation...")
    metrics_df = run_cross_validation(
        adata_train, adata_test, 
        args.training_input,
    	args.gene_column,
        args.use_arches,
        args.cancer_types,
        args.seed,
        scvi_config, fanvi_config
    )
    metrics_df['training_input'] = Path(args.training_input)
    
    # Save results
    metrics_df.to_csv(args.output_csv, index=False)
    print(f"Results saved to {args.output_csv}")


if __name__ == "__main__":
    main()