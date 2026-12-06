"""Additional batch views and diagnostics from saved Stage 2 coordinates; no fitting or simulation."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .simulation import sha256_file
from .visualization import BATCH_COLORS, CELL_TYPE_COLORS, knn_indices

CONDITION_COLORS = {'clean': '#0072B2', 'distorted': '#E69F00'}
FOCUS_TYPES = ['Macrophages','DCIS','T_Cells','Endothelial']
LABELS = {'T_Cells':'T Cells', 'Invasive_Tumor':'Invasive Tumor', 'B_Cells':'B Cells'}


def verify_frozen_inputs(root, snapshot):
    for name,record in snapshot['frozen_files'].items():
        path=Path(root)/name
        assert sha256_file(path)==record['sha256'],name
        if 'mtime_ns' in record:
            assert path.stat().st_mtime_ns==record['mtime_ns'],f'Existing input was rewritten: {name}'


def freeze_existing_inputs(root, destination):
    """Create the initial read-only-input record once; enforce it on subsequent replays."""
    root,destination=Path(root),Path(destination)
    if destination.exists():
        snapshot=json.loads(destination.read_text())
        verify_frozen_inputs(root,snapshot)
        return snapshot
    base=root/'results/batch_simulation'
    index=pd.read_csv(base/'manifests/simulation_artifacts.csv')
    paths={}
    for _,row in index.iterrows():
        data=root/row['path']
        paths[row['path']]={'sha256':sha256_file(data),'mtime_ns':data.stat().st_mtime_ns}
        paths[row['parameters_path']]={'sha256':sha256_file(root/row['parameters_path'])}
        for name in ['coordinates.csv.gz','joint_pca.npz','embedding_manifest.json','paired_diagnostics.csv.gz','batch_silhouette_by_cell_type.csv']:
            path=base/'umap'/row['id']/name
            paths[str(path.relative_to(root))]={'sha256':sha256_file(path),'mtime_ns':path.stat().st_mtime_ns}
    for name in ['results/batch_simulation/umap/cohort.csv','results/batch_simulation/umap/cohort_indices.npy',
                 'src/amici_batch_effects/visualization.py','src/amici_batch_effects/simulation.py','configs/batch_simulation.json']:
        paths[name]={'sha256':sha256_file(root/name)}
    design=json.loads((base/'manifests/design.json').read_text())
    for name,expected in design['protected_stage1_files'].items():
        path=Path(name)
        assert sha256_file(path)==expected,name
        paths[str(path.relative_to(root))]={'sha256':expected}
    snapshot={'frozen_files':paths,'stage1_and_existing_data_preserved':True}
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(snapshot,indent=2)+'\n')
    verify_frozen_inputs(root,snapshot)
    return snapshot


def matching_coordinates(coordinates, cohort):
    """Align clean and distorted rows by ID, verifying that both conditions have the same metadata."""
    frames=[]
    for condition in ['clean','distorted']:
        frame=coordinates.loc[coordinates.condition==condition].copy()
        assert len(frame)==len(cohort) and frame.cell_id.is_unique
        assert set(frame.cell_id)==set(cohort.cell_id)
        frame=frame.set_index('cell_id').loc[cohort.cell_id].reset_index()
        for column in ['cell_type','technical_batch']:
            np.testing.assert_array_equal(frame[column],cohort[column])
        assert np.isfinite(frame[['UMAP1','UMAP2']]).all().all()
        frames.append(frame)
    return frames


def within_type_neighbors(clean_pc, distorted_pc, cohort, k=15):
    """Restrict candidate neighbors to the query's biological type; remove self by identity."""
    assert clean_pc.shape==distorted_pc.shape and clean_pc.shape[0]==len(cohort)
    result=cohort[['cell_id','cell_type','technical_batch']].copy().reset_index(drop=True)
    types=cohort.cell_type.to_numpy()
    batch=cohort.technical_batch.to_numpy()
    for ct in sorted(set(types)):
        positions=np.flatnonzero(types==ct)
        labels=batch[positions]
        local_k=min(k,len(positions)-1)
        if local_k<1 or set(labels)!={'A','B'}:
            raise ValueError(f'Insufficient A/B representation for {ct}')
        clean_nn=knn_indices(clean_pc[positions],local_k)
        distorted_nn=knn_indices(distorted_pc[positions],local_k)
        n_same=np.array([(labels==label).sum() for label in labels])
        expected=(n_same-1)/(len(positions)-1)
        if (expected<=0).any():
            raise ValueError(f'Enrichment requires at least two cells in each batch of {ct}')
        clean_count=(labels[clean_nn]==labels[:,None]).sum(axis=1)
        distorted_count=(labels[distorted_nn]==labels[:,None]).sum(axis=1)
        values={'within_type_k':local_k,'type_cells':len(positions),
            'expected_same_batch_fraction':expected,
            'clean_same_batch_neighbor_count':clean_count,'distorted_same_batch_neighbor_count':distorted_count,
            'clean_same_batch_fraction':clean_count/local_k,'distorted_same_batch_fraction':distorted_count/local_k,
            'clean_batch_enrichment':clean_count/local_k/expected,
            'distorted_batch_enrichment':distorted_count/local_k/expected,
            'within_type_pca_neighbor_preservation':np.array([len(set(a)&set(b))/local_k for a,b in zip(clean_nn,distorted_nn)])}
        for column,value in values.items():
            result.loc[positions,column]=value
    result['batch_enrichment_change_from_clean']=result.distorted_batch_enrichment-result.clean_batch_enrichment
    return result


def _limits(frames):
    xy=np.vstack([frame[['UMAP1','UMAP2']].to_numpy() for frame in frames])
    low,high=xy.min(0),xy.max(0)
    pad=np.maximum(high-low,1)*.04
    return ((low[0]-pad[0],high[0]+pad[0]),(low[1]-pad[1],high[1]+pad[1]))


def _axes(ax,limits):
    ax.set(xlim=limits[0],ylim=limits[1],xlabel='UMAP 1',ylabel='UMAP 2',aspect='equal')
    ax.spines[['top','right']].set_visible(False)


def _legend(palette,labels=None):
    return [Line2D([],[],marker='o',ls='',color=color,label=(labels or {}).get(label,label),markersize=5)
            for label,color in palette.items()]


def _save(fig,path):
    fig.savefig(path.with_suffix('.png'),dpi=160,bbox_inches='tight')
    fig.savefig(path.with_suffix('.svg'),bbox_inches='tight')
    plt.close(fig)


def _overlay(ax,clean,distorted,limits):
    a=clean[clean.technical_batch=='B']
    b=distorted[distorted.technical_batch=='B']
    np.testing.assert_array_equal(a.cell_id,b.cell_id)
    points=pd.concat([a.assign(condition='clean'),b.assign(condition='distorted')],ignore_index=True)
    # Fixed interleaving prevents the last condition from always covering the first.
    order=np.random.default_rng(20261029).permutation(len(points))
    points=points.iloc[order]
    ax.scatter(points.UMAP1,points.UMAP2,c=points.condition.map(CONDITION_COLORS),s=5,alpha=.42,
               linewidths=0,rasterized=True)
    _axes(ax,limits)
    return len(a)


def _batch_scatter(ax,points,limits):
    assert points.cell_id.is_unique
    order=np.random.default_rng(20261029).permutation(len(points))
    points=points.iloc[order]
    ax.scatter(points.UMAP1,points.UMAP2,c=points.technical_batch.map(BATCH_COLORS),s=6,alpha=.6,
               linewidths=0,rasterized=True)
    _axes(ax,limits)


def plot_saved_comparisons(clean_coords,distorted_coords,spec,folder):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    limits=_limits([clean_coords,distorted_coords])
    title=f"{spec['method']} · strength {spec['strength']:g} · seed {spec['seed']}"
    fig,ax=plt.subplots(figsize=(7,6))
    n=_overlay(ax,clean_coords,distorted_coords,limits)
    ax.set_title(f'{title}\nBatch B only · {n:,} matched IDs per condition',fontsize=11)
    ax.legend(handles=_legend(CONDITION_COLORS,{'clean':'Original clean expression','distorted':'Distorted expression'}),frameon=False)
    fig.tight_layout();_save(fig,folder/'batch_B_clean_vs_distorted')
    overlay=pd.concat([clean_coords[clean_coords.technical_batch=='B'],distorted_coords[distorted_coords.technical_batch=='B']],ignore_index=True)
    assert not overlay.duplicated(['condition','cell_id']).any()
    overlay[['cell_id','condition','technical_batch','cell_type','UMAP1','UMAP2']].to_csv(folder/'batch_B_overlay_points.csv.gz',index=False)
    fig,ax=plt.subplots(figsize=(7,6))
    _batch_scatter(ax,distorted_coords,limits)
    ax.set_title(f'{title}\nDistorted condition only · {len(distorted_coords):,} unique cells',fontsize=11)
    ax.legend(handles=_legend(BATCH_COLORS,{'A':'Technical batch A','B':'Technical batch B'}),frameon=False)
    fig.tight_layout();_save(fig,folder/'distorted_technical_batches')
    types=[ct for ct in FOCUS_TYPES+list(CELL_TYPE_COLORS) if ct in set(distorted_coords.cell_type)]
    types=list(dict.fromkeys(types))
    fig,axes=plt.subplots(int(np.ceil(len(types)/4)),4,figsize=(15,7),squeeze=False)
    for ax,ct in zip(axes.flat,types):
        before=clean_coords[clean_coords.cell_type==ct]
        after=distorted_coords[distorted_coords.cell_type==ct]
        ct_limits=_limits([before,after])
        _batch_scatter(ax,after,ct_limits)
        sizes=after.technical_batch.value_counts()
        ax.set_title(f"{LABELS.get(ct,ct)}\nA={sizes.get('A',0)}, B={sizes.get('B',0)}",fontsize=10)
    for ax in list(axes.flat)[len(types):]: ax.axis('off')
    fig.legend(handles=_legend(BATCH_COLORS,{'A':'Technical batch A','B':'Technical batch B'}),loc='lower right',frameon=False)
    fig.suptitle(f'{title}\nDistorted cells by biological type · saved joint coordinates, panels cropped by type',fontsize=12)
    fig.tight_layout(rect=(0,.02,1,.91));_save(fig,folder/'cell_type_technical_batches')
    return {'overlay_B_pairs':n,'overlay_points':2*n,'distorted_unique_cells':len(distorted_coords),
            'cell_types':types,'global_xlim':list(limits[0]),'global_ylim':list(limits[1])}


def analyze_saved_arm(root,spec,cohort,out):
    root,out=Path(root),Path(out)
    source=root/'results/batch_simulation/umap'/spec['id']
    coords=pd.read_csv(source/'coordinates.csv.gz',dtype={'cell_id':str})
    clean_coords,distorted_coords=matching_coordinates(coords,cohort)
    pca=np.load(source/'joint_pca.npz',allow_pickle=False)
    np.testing.assert_array_equal(pca['cell_ids'],cohort.cell_id)
    n=len(cohort)
    pcs=pca['pcs']
    assert pcs.shape[0]==2*n
    rows=within_type_neighbors(pcs[:n],pcs[n:],cohort,k=15)
    previous=pd.read_csv(source/'paired_diagnostics.csv.gz',dtype={'cell_id':str})
    assert previous.cell_id.is_unique
    previous=previous.set_index('cell_id').loc[cohort.cell_id]
    for column in ['expression_neighbor_overlap','expression_clean_cell_type_agreement',
                   'expression_distorted_cell_type_agreement','pca_pair_distance','umap_pair_distance']:
        rows[column]=previous[column].to_numpy()
    silhouettes=pd.read_csv(source/'batch_silhouette_by_cell_type.csv').set_index('cell_type')
    folder=out/spec['id']
    folder.mkdir(parents=True,exist_ok=True)
    rows.to_csv(folder/'within_cell_type_diagnostics.csv.gz',index=False)
    records=[]
    for ct,values in rows.groupby('cell_type',sort=True):
        for query_batch in ['all','A','B']:
            group=values if query_batch=='all' else values[values.technical_batch==query_batch]
            record={**spec,'cell_type':ct,'query_batch':query_batch,'cells':len(group),
                    'within_type_k':int(group.within_type_k.iloc[0]),
                    'clean_batch_silhouette':float(silhouettes.loc[ct,'clean_batch_silhouette']),
                    'distorted_batch_silhouette':float(silhouettes.loc[ct,'distorted_batch_silhouette'])}
            for column in ['expected_same_batch_fraction','clean_same_batch_fraction','distorted_same_batch_fraction',
                           'clean_batch_enrichment','distorted_batch_enrichment','batch_enrichment_change_from_clean',
                           'within_type_pca_neighbor_preservation','expression_neighbor_overlap',
                           'expression_clean_cell_type_agreement','expression_distorted_cell_type_agreement']:
                record[column]=float(group[column].mean())
            record['cell_type_agreement_change']=record['expression_distorted_cell_type_agreement']-record['expression_clean_cell_type_agreement']
            records.append(record)
    summary=pd.DataFrame(records)
    summary.to_csv(folder/'per_cell_type_summary.csv',index=False)
    plotted=plot_saved_comparisons(clean_coords,distorted_coords,spec,folder)
    manifest={'specification':spec,'plots':plotted,'cohort_cells':n,'fit_performed':False,
        'source_coordinates_sha256':sha256_file(source/'coordinates.csv.gz'),
        'source_pca_sha256':sha256_file(source/'joint_pca.npz'),
        'source_paired_diagnostics_sha256':sha256_file(source/'paired_diagnostics.csv.gz'),
        'source_silhouette_sha256':sha256_file(source/'batch_silhouette_by_cell_type.csv')}
    (folder/'source_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return summary


def control_contrasts(table,keys,metrics):
    """Seed-matched differences to identity and to the empirical Poisson noise control."""
    outputs=[]
    for control in ['no_distortion','stochastic_resampling']:
        reference=table[table.method==control][keys+metrics].copy()
        assert not reference.duplicated(keys).any()
        reference=reference.rename(columns={metric:metric+'_control' for metric in metrics})
        merged=table.merge(reference,on=keys,how='left',validate='many_to_one')
        assert merged[[metric+'_control' for metric in metrics]].notna().all().all()
        for metric in metrics:
            merged[metric+'_difference']=merged[metric]-merged[metric+'_control']
        merged['control']=control
        outputs.append(merged)
    return pd.concat(outputs,ignore_index=True)


def aggregate_conditions(per_type):
    results=[]
    for identifier,table in per_type.groupby('id',sort=False):
        all_queries=table[table.query_batch=='all']
        b=table[table.query_batch=='B']
        record={key:all_queries.iloc[0][key] for key in ['id','method','strength','seed']}
        for source,target in [('distorted_same_batch_fraction','within_type_same_batch_fraction'),
                              ('distorted_batch_enrichment','within_type_batch_enrichment'),
                              ('distorted_batch_silhouette','within_type_batch_silhouette')]:
            record[target]=float(np.average(all_queries[source],weights=all_queries.cells))
        for source,target in [('expression_neighbor_overlap','expression_neighbor_preservation_B'),
                              ('expression_clean_cell_type_agreement','clean_cell_type_agreement_B'),
                              ('expression_distorted_cell_type_agreement','cell_type_agreement_B'),
                              ('within_type_pca_neighbor_preservation','within_type_pca_neighbor_preservation_B')]:
            record[target]=float(np.average(b[source],weights=b.cells))
        record['cell_type_agreement_change_B']=record['cell_type_agreement_B']-record['clean_cell_type_agreement_B']
        record['macro_cell_type_agreement_B']=float(b.expression_distorted_cell_type_agreement.mean())
        results.append(record)
    return pd.DataFrame(results)


def _condition_label(method,strength):
    labels={'no_distortion':'Identity','stochastic_resampling':'Poisson noise',
            'lognormal':'Log-normal σ','library_size':'Library ×','capture_thinning':'Capture p','gene_detection':'Detection s'}
    return labels[method]+('' if method in ['no_distortion','stochastic_resampling'] else f' {strength:g}')


def plot_condition_comparison(conditions,contrasts,specs,out):
    order=[(s['method'],s['strength']) for s in specs if s['seed']==specs[0]['seed']]
    means=conditions.groupby(['method','strength']).mean(numeric_only=True)
    noise=contrasts[contrasts.control=='stochastic_resampling'].groupby(['method','strength']).mean(numeric_only=True)
    columns=[('within_type_batch_enrichment_difference','Within-type enrichment\nΔ vs Poisson control','RdBu_r','+.2f',True),
             ('within_type_batch_silhouette_difference','Within-type silhouette\nΔ vs Poisson control','RdBu_r','+.3f',True),
             ('expression_neighbor_preservation_B','Expression neighbors\nretained (B)','viridis','.1%',False),
             ('cell_type_agreement_B','Same biological type\nneighbors (B)','viridis','.1%',False),
             ('cell_type_agreement_change_B','Type agreement change\nfrom clean (pp)','RdBu','+.1%',False)]
    fig,axes=plt.subplots(1,len(columns),figsize=(14,8.5),sharey=True)
    for ax,(metric,title,cmap,fmt,use_noise) in zip(axes,columns):
        source=noise if use_noise else means
        values=np.array([source.loc[pair,metric] for pair in order])
        if metric=='cell_type_agreement_change_B': values=100*values
        if 'RdBu' in cmap:
            limit=max(abs(values).max(),1e-4);low,high=-limit,limit
        else: low,high=0,1
        im=ax.imshow(values[:,None],aspect='auto',cmap=cmap,vmin=low,vmax=high)
        for i,value in enumerate(values):
            normalized=(value-low)/max(high-low,1e-12)
            color='white' if normalized<.22 or normalized>.78 else 'black'
            ax.text(0,i,(format(value,'+.1f')+' pp') if metric=='cell_type_agreement_change_B' else format(value,fmt),ha='center',va='center',fontsize=9,color=color)
        ax.set(title=title,xticks=[])
        fig.colorbar(im,ax=ax,fraction=.06,pad=.03)
    axes[0].set_yticks(range(len(order)),[_condition_label(*pair) for pair in order],fontsize=10)
    fig.suptitle('Saved Stage 2 conditions · means of three simulation seeds\nBatch enrichment/silhouette: all A/B queries within type · preservation/type agreement: B queries',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.92));_save(fig,Path(out)/'condition_comparison')


def plot_overlay_montages(root,specs,cohort,out):
    seed=specs[0]['seed']
    selected=[]
    for method in ['no_distortion','stochastic_resampling','lognormal','library_size','capture_thinning','gene_detection']:
        candidates=[s for s in specs if s['seed']==seed and s['method']==method]
        magnitude=lambda s: abs(np.log2(s['strength'])) if method=='library_size' else (1-s['strength'] if method=='capture_thinning' else s['strength'])
        selected.append(max(candidates,key=magnitude))
    groups=[('methods_overlay',selected,2,3),
            ('lognormal_strength_overlay',[s for s in specs if s['seed']==seed and s['method']=='lognormal'],1,3)]
    for name,selection,nrows,ncols in groups:
        fig,axes=plt.subplots(nrows,ncols,figsize=(14,4.4*nrows),squeeze=False)
        for ax,spec in zip(axes.flat,selection):
            coords=pd.read_csv(Path(root)/'results/batch_simulation/umap'/spec['id']/'coordinates.csv.gz',dtype={'cell_id':str})
            clean,distorted=matching_coordinates(coords,cohort)
            _overlay(ax,clean,distorted,_limits([clean,distorted]))
            ax.set_title(_condition_label(spec['method'],spec['strength']),fontsize=11)
        fig.legend(handles=_legend(CONDITION_COLORS,{'clean':'Original clean B','distorted':'Distorted B'}),loc='lower center',ncol=2,frameon=False)
        fig.suptitle(f'Batch B shifts · seed {seed}\nEach panel reuses its saved joint fit; UMAP axes vary across conditions',fontsize=12)
        fig.tight_layout(rect=(0,.06,1,.91));_save(fig,Path(out)/name)
