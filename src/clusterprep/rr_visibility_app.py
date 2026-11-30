"""Launch with streamlit run this_file.py -- --output /path/to/pilot."""
import argparse
from pathlib import Path
import pandas as pd
import streamlit as st
from clusterprep.rr_visibility import LABELS, annotate, export, mixed_order


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root = Path(args.output).resolve()
    st.set_page_config(page_title='Radio relic visibility review', layout='wide')
    st.title('Radio relic visibility review')
    st.caption('Judge visibility primarily from the actual CNN input. Scores are ranking heuristics, not probabilities or astrophysical ground truth.')
    if not (root/'scores.csv').exists():
        st.info('No processed candidates yet. Run the pilot first.'); return
    rows = export(root)
    if not rows:
        st.info('No processed candidates yet.'); return
    reviewed = sum(bool(r.get('annotation')) for r in rows)
    st.write(f'{reviewed} reviewed · {len(rows)-reviewed} remaining · {len(rows)} processed projections')
    if (root/'summary.json').exists():
        import json
        summary = json.loads((root/'summary.json').read_text())
        if not summary.get('complete'):
            st.warning(f"Pilot incomplete: {summary['failed_or_blocked']} failed, blocked or deferred candidates. See failures.csv.")
    snapshots = st.sidebar.multiselect('Snapshot', sorted({r['snapshot'] for r in rows}))
    projections = st.sidebar.multiselect('Projection', ['x','y','z'])
    statuses = st.sidebar.multiselect('Annotation status', ['Unannotated']+LABELS)
    order = st.sidebar.selectbox('Review order', ['Mixed score quantiles', 'Highest score first', 'Lowest score first'])
    filtered = [r for r in rows if (not snapshots or r['snapshot'] in snapshots)
                and (not projections or r['projection'] in projections)
                and (not statuses or (r.get('annotation') or 'Unannotated') in statuses)]
    filtered = mixed_order(filtered) if order == 'Mixed score quantiles' else sorted(filtered, key=lambda r: float(r['visibility_score']), reverse=order == 'Highest score first')
    if not filtered:
        st.info('No candidates match these filters.'); return
    ids = [r['sample_id'] for r in filtered]
    if st.session_state.get('candidate') not in ids:
        st.session_state.candidate = ids[0]
    current = st.selectbox('Candidate', ids, key='candidate')
    index = ids.index(current); row = filtered[index]
    def move(delta):
        st.session_state.candidate = ids[(index+delta)%len(ids)]
    prev, counter, nxt = st.columns([1,3,1])
    prev.button('Previous', on_click=move, args=(-1,))
    counter.write(f'{index+1} / {len(ids)} in this queue')
    nxt.button('Next', on_click=move, args=(1,))
    left, right = st.columns(2)
    left.image(str(root/row['original_preview']), caption='Original logarithmic simulation · full 500 × 500 map', use_container_width=True)
    right.image(str(root/row['pre_cnn_preview']), caption='Actual 128 × 128 CNN tensor · noise-referenced asinh · fixed display [0,1]', use_container_width=True)
    keys = ['snapshot','halo_id','projection','redshift','visibility_score','extended_snr_score','extent_score',
            'morphology_score','cnn_visibility_score','tau','eta','reference_lotss_id','beam_arcsec',
            'noise_rms','extended_snr','region_beams','elongation','uncertain','uncertainty_reason','cross_snapshot_identity']
    st.dataframe(pd.DataFrame([(k,row.get(k,'')) for k in keys], columns=['Metric','Value']), hide_index=True)
    with st.expander('Full regeneration metadata and source-region metrics'):
        st.json(row)
    existing = row.get('annotation')
    with st.form(f'annotation_{current}'):
        decision = st.radio('Manual visibility', LABELS, index=LABELS.index(existing) if existing in LABELS else 3)
        comment = st.text_area('Optional comment', value=row.get('comment',''))
        save = st.form_submit_button('Save decision')
        if save:
            annotate(root, current, decision, comment)
            st.success('Decision saved. Use Next to continue.'); st.rerun()
    st.sidebar.caption('Decisions save immediately on Save decision; revisit any candidate to revise. Use one local reviewer session at a time.')
    for filename in ['annotations.csv','selected_projections.csv','annotated_candidates.csv','unannotated_candidates.csv']:
        st.sidebar.download_button(f'Download {filename}', (root/filename).read_bytes(), file_name=filename, mime='text/csv')
    if st.sidebar.button('Export including marginal examples'):
        export(root, include_marginal=True)
    if (root/'selected_with_marginal.csv').exists():
        st.sidebar.download_button('Download optional marginal manifest', (root/'selected_with_marginal.csv').read_bytes(), file_name='selected_with_marginal.csv')


if __name__ == '__main__':
    main()
