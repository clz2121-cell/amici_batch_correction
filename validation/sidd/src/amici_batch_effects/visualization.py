"""Joint clean/distorted expression UMAPs and paired neighborhood diagnostics."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits
from umap import UMAP

from .simulation import matrix_digest, sha256_file

CELL_TYPE_COLORS = {
    'B_Cells': '#009E73', 'DCIS': '#E69F00', 'Endothelial': '#277987',
    'Invasive_Tumor': '#cf4242', 'Macrophages': '#8C6BB1',
    'Myoepi': '#823960', 'T_Cells': '#56B4E9',
}
BATCH_COLORS = {'A': '#4878a8', 'B': '#d65f5f'}


def select_cohort(assignment, n, seed):
    """Proportional stratified sample by biological type × batch, fixed for all arms."""
    if not 2 <= n <= len(assignment):
        raise ValueError('Invalid cohort size.')
    groups = list(assignment.groupby(['cell_type','technical_batch'],sort=True).indices.values())
    exact = np.array([len(g)*n/len(assignment) for g in groups])
    quota = np.floor(exact).astype(int)
    remainder = n-quota.sum()
    quota[np.argsort(-(exact-quota),kind='stable')[:remainder]] += 1
    rng = np.random.default_rng(seed)
    selected = np.sort(np.concatenate([rng.choice(g,size=k,replace=False) for g,k in zip(groups,quota)]))
    assert len(selected) == n
    return selected


def knn_indices(x, k):
    """Exclude each query's own identity explicitly, including tied all-zero cells."""
    if not 1 <= k < x.shape[0]:
        raise ValueError('k must be smaller than the cohort.')
    with threadpool_limits(limits=2):
        neighbors = NearestNeighbors(n_neighbors=k+1,metric='euclidean',algorithm='brute',n_jobs=1).fit(x)
        candidates = neighbors.kneighbors(x,return_distance=False)
    return np.vstack([row[row != i][:k] for i,row in enumerate(candidates)])


def neighborhood_rows(clean_x, distorted_x, clean_pc, distorted_pc, assignment, k):
    rows = assignment[['cell_id','cell_type','technical_batch']].copy()
    types = assignment.cell_type.to_numpy()
    batch = assignment.technical_batch.to_numpy()
    for name, before, after in [('expression',clean_x,distorted_x),('pca',clean_pc,distorted_pc)]:
        original = knn_indices(before,k)
        changed = knn_indices(after,k)
        rows[f'{name}_neighbor_overlap'] = [len(set(a)&set(b))/k for a,b in zip(original,changed)]
        rows[f'{name}_clean_cell_type_agreement'] = (types[original] == types[:,None]).mean(axis=1)
        rows[f'{name}_distorted_cell_type_agreement'] = (types[changed] == types[:,None]).mean(axis=1)
        rows[f'{name}_clean_same_batch_fraction'] = (batch[original] == batch[:,None]).mean(axis=1)
        rows[f'{name}_distorted_same_batch_fraction'] = (batch[changed] == batch[:,None]).mean(axis=1)
    rows['expression_pair_distance'] = np.sqrt(np.asarray((distorted_x-clean_x).multiply(distorted_x-clean_x).sum(1)).ravel())
    rows['pca_pair_distance'] = np.linalg.norm(distorted_pc-clean_pc,axis=1)
    return rows


def conditional_batch_silhouette(pcs, assignment):
    """Batch silhouette within each cell type, avoiding between-type separation as a batch score."""
    rows = []
    types = assignment.cell_type.to_numpy()
    batch = assignment.technical_batch.to_numpy()
    with threadpool_limits(limits=2):
        for ct in sorted(set(types)):
            select = np.flatnonzero(types == ct)
            if len(select) < 3 or len(set(batch[select])) != 2:
                raise ValueError(f'Insufficient batch representation for {ct}.')
            value = silhouette_samples(pcs[select],batch[select],metric='euclidean')
            rows.append({'cell_type':ct,'cells':len(select),'batch_silhouette':float(value.mean())})
    return pd.DataFrame(rows)


def _finish(fig, path):
    fig.savefig(path.with_suffix('.png'),dpi=160,bbox_inches='tight')
    fig.savefig(path.with_suffix('.svg'),bbox_inches='tight')
    plt.close(fig)


def _scatter_labels(ax, xy, labels, palette):
    for label,color in palette.items():
        mask = labels == label
        ax.scatter(xy[mask,0],xy[mask,1],s=3,c=color,alpha=.65,linewidths=0,rasterized=True)
    ax.set(xticks=[],yticks=[],xlabel='UMAP 1',ylabel='UMAP 2')
    ax.spines[['top','right']].set_visible(False)


def plot_joint_views(coordinates, assignment, spec, folder):
    n = len(assignment)
    clean, distorted = coordinates[:n],coordinates[n:]
    fig, axes = plt.subplots(2,2,figsize=(12,9),sharex=True,sharey=True)
    for col,(condition,xy) in enumerate([('Clean',clean),('Distorted',distorted)]):
        _scatter_labels(axes[0,col],xy,assignment.cell_type.to_numpy(),CELL_TYPE_COLORS)
        _scatter_labels(axes[1,col],xy,assignment.technical_batch.to_numpy(),BATCH_COLORS)
        axes[0,col].set_title(condition+' · biological cell type')
        axes[1,col].set_title(condition+' · technical batch')
    handles = [Line2D([],[],marker='o',ls='',color=color,label=ct) for ct,color in CELL_TYPE_COLORS.items()]
    fig.legend(handles=handles,loc='center left',bbox_to_anchor=(.81,.72),frameon=False,fontsize=9)
    handles = [Line2D([],[],marker='o',ls='',color=color,label=f'Batch {batch}') for batch,color in BATCH_COLORS.items()]
    fig.legend(handles=handles,loc='center left',bbox_to_anchor=(.81,.28),frameon=False)
    fig.suptitle(f"{spec['method']} · strength {spec['strength']:g} · seed {spec['seed']}\nOne joint PCA/UMAP fit; {n:,} matched cells per condition",fontsize=12)
    fig.subplots_adjust(right=.80,top=.90,hspace=.12,wspace=.08)
    _finish(fig,folder/'joint_umap')


def plot_displacements(coordinates, pcs, assignment, spec, folder, arrows, seed):
    n = len(assignment)
    rng = np.random.default_rng(seed)
    select = np.sort(rng.choice(n,min(arrows,n),replace=False))
    batch = assignment.technical_batch.to_numpy()
    fig, axes = plt.subplots(1,2,figsize=(12,5))
    for ax,space,title in zip(axes,[coordinates,pcs[:,:2]],['Joint UMAP','Joint PCA (PC1/PC2 only)']):
        before,after = space[:n],space[n:]
        ax.scatter(before[:,0],before[:,1],s=2,c='0.8',alpha=.25,rasterized=True)
        for group,color in BATCH_COLORS.items():
            chosen = select[batch[select] == group]
            move = after[chosen]-before[chosen]
            ax.quiver(before[chosen,0],before[chosen,1],move[:,0],move[:,1],angles='xy',scale_units='xy',scale=1,
                      width=.002,color=color,alpha=.65,rasterized=True)
            ax.scatter(after[chosen,0],after[chosen,1],s=5,c=color,label=group,rasterized=True)
        ax.set_title(title)
        ax.legend(title='Technical batch',frameon=False)
        ax.set_xlabel('Dimension 1'); ax.set_ylabel('Dimension 2')
    fig.suptitle(f"{spec['method']} · {spec['strength']:g} · seed {spec['seed']} · {len(select)} fixed paired arrows")
    fig.tight_layout()
    _finish(fig,folder/'paired_displacement')


def joint_embedding(clean, distorted, assignment, indices, spec, config, folder, data_path):
    """Fit PCA and UMAP to the actual two expression matrices and record verifiable inputs."""
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    cohort = assignment.iloc[indices].reset_index(drop=True)
    clean_x = clean.X[indices].tocsr()
    distorted_x = distorted.X[indices].tocsr()
    joint_x = sparse.vstack([clean_x,distorted_x],format='csr').toarray()
    n = len(indices)
    with threadpool_limits(limits=2):
        pca = PCA(n_components=config['n_pcs'],svd_solver='randomized',random_state=config['random_state'],iterated_power=4)
        pca.fit(joint_x)
        pcs = pca.transform(joint_x).astype(np.float32)
    assert pcs.shape == (2*n,config['n_pcs']) and np.isfinite(pcs).all()
    np.testing.assert_allclose(pcs,(joint_x-pca.mean_)@pca.components_.T,rtol=2e-4,atol=2e-5)
    # No existing AnnData UMAP/PCA coordinates are read or passed to this fit.
    reducer = UMAP(n_neighbors=config['n_neighbors'],min_dist=config['min_dist'],n_epochs=config['n_epochs'],
                   random_state=config['random_state'],transform_seed=config['random_state'],
                   n_jobs=config['n_jobs'],metric=config['metric'])
    coordinates = reducer.fit_transform(pcs)
    np.testing.assert_array_equal(reducer._raw_data,pcs)
    assert coordinates.shape == (2*n,2) and np.isfinite(coordinates).all()
    original_digest,distorted_digest = matrix_digest(clean_x),matrix_digest(distorted_x)
    if spec['method'] == 'no_distortion':
        assert original_digest == distorted_digest
        np.testing.assert_allclose(pcs[:n],pcs[n:],atol=2e-6)
    else:
        assert original_digest != distorted_digest, 'The visualized expression was not modified.'
        assert np.linalg.norm(pcs[:n]-pcs[n:]) > 0
    metadata = pd.concat([cohort.assign(condition='clean'),cohort.assign(condition='distorted')],ignore_index=True)
    metadata['UMAP1'],metadata['UMAP2'] = coordinates[:,0],coordinates[:,1]
    metadata.to_csv(folder/'coordinates.csv.gz',index=False)
    np.savez_compressed(folder/'joint_pca.npz',pcs=pcs,components=pca.components_,mean=pca.mean_,
                        explained_variance_ratio=pca.explained_variance_ratio_,cell_ids=cohort.cell_id.to_numpy(dtype=str))
    rows = neighborhood_rows(clean_x,distorted_x,pcs[:n],pcs[n:],cohort,config['n_neighbors'])
    rows['umap_pair_distance'] = np.linalg.norm(coordinates[:n]-coordinates[n:],axis=1)
    # Independent fits have arbitrary UMAP scale; normalize only for descriptive cross-arm plots.
    clean_umap_nn = knn_indices(coordinates[:n],config['n_neighbors'])
    reference_distances = np.linalg.norm(coordinates[:n,None,:]-coordinates[:n][clean_umap_nn],axis=2)
    scale = float(np.median(reference_distances))
    rows['umap_pair_distance_in_clean_knn_units'] = rows.umap_pair_distance/max(scale,np.finfo(float).eps)
    rows.to_csv(folder/'paired_diagnostics.csv.gz',index=False)
    silhouette_before = conditional_batch_silhouette(pcs[:n],cohort).rename(columns={'batch_silhouette':'clean_batch_silhouette'})
    silhouette_after = conditional_batch_silhouette(pcs[n:],cohort).rename(columns={'batch_silhouette':'distorted_batch_silhouette'})
    silhouettes = silhouette_before.merge(silhouette_after,on=['cell_type','cells'],validate='one_to_one')
    silhouettes.to_csv(folder/'batch_silhouette_by_cell_type.csv',index=False)
    summaries = []
    numeric = rows.select_dtypes('number').columns
    for batch in ['A','B']:
        selected = rows[rows.technical_batch == batch]
        summary = {'id':spec['id'],'method':spec['method'],'strength':spec['strength'],'seed':spec['seed'],
                   'batch':batch,'cohort_cells':len(selected)}
        for column in numeric:
            summary[column+'_mean'] = float(selected[column].mean())
            if 'pair_distance' in column:
                summary[column+'_median'] = float(selected[column].median())
        summary['clean_conditional_batch_silhouette'] = float(np.average(silhouettes.clean_batch_silhouette,weights=silhouettes.cells))
        summary['distorted_conditional_batch_silhouette'] = float(np.average(silhouettes.distorted_batch_silhouette,weights=silhouettes.cells))
        summaries.append(summary)
    summary = pd.DataFrame(summaries)
    summary.to_csv(folder/'summary.csv',index=False)
    plot_joint_views(coordinates,cohort,spec,folder)
    plot_displacements(coordinates,pcs,cohort,spec,folder,config['paired_arrows'],config['cohort_seed'])
    manifest = {'id':spec['id'],'parameters':config,'adata_sha256':sha256_file(data_path),
                'clean_expression_cohort_sha256':original_digest,'distorted_expression_cohort_sha256':distorted_digest,
                'joint_pca_sha256':sha256_file(folder/'joint_pca.npz'),
                'coordinates_sha256':sha256_file(folder/'coordinates.csv.gz'),
                'n_observations':2*n,'n_matching_pairs':n,
                'pca_explained_variance_fraction':float(pca.explained_variance_ratio_.sum()),
                'umap_received_verified_modified_pca':True,'clean_umap_knn_distance_scale':scale,
                'note':'Joint embedding per arm. Raw UMAP distances across fits are not calibrated effect sizes.'}
    (folder/'embedding_manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    return summary
