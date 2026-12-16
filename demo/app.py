import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd
from dr.inference import compare
st.set_page_config(layout='wide')
st.title('Retinal domain adaptation')
st.caption('Coursework only. Scores are logits. Heatmaps show influence on the DR score, not verified lesions.')
live,results,drift=st.tabs(['Compare models','Adaptation results','Thresholds'])
with live:
    st.write('ResNet-18 · 100 target patients · seed 0 · fold 0')
    photos=sorted(Path('examples').glob('*.png'))
    p=st.selectbox('Held-out photograph',photos,format_func=lambda f:f.stem)
    uploaded=st.file_uploader('Or use a de-identified image',type=['png','jpg','jpeg'])
    if uploaded is None:
        label=pd.read_csv('splits/deepdrid.csv').set_index('image_id').loc[p.stem,'grade']
        st.write(f'Reference grade {int(label)}')
    if Path('local/demo/distill.pt').exists():
        for col,(name,score,cut,im,cam) in zip(st.columns(3),compare(uploaded or p)):
            col.subheader(name.title())
            col.write(('DR' if score>=cut else 'No DR')+f' · {score:.2f} vs cutoff {cut:.2f}')
            fig,ax=plt.subplots(figsize=(3,3))
            ax.imshow(im)
            ax.imshow(cam,cmap='inferno',alpha=.6*cam/(cam.max()+1e-9))
            ax.axis('off')
            col.pyplot(fig)
            plt.close(fig)
    else:st.info('Export demo weights using the training notebook.')
with results:
    df=pd.read_csv('results/pilot.csv')
    st.write('Pilot balanced accuracy · mean of three folds')
    n=st.radio('Labelled patients',[25,100],horizontal=True)
    st.bar_chart(df[df.patients==n].pivot(index='method',columns='domain',values='balanced'))
    if Path('results/metrics.csv').exists():
        m=pd.read_csv('results/metrics.csv')
        net=st.selectbox('Expanded model',m.net.unique())
        st.line_chart(m[(m.net==net)&(m.domain=='target')].pivot_table(index='patients',columns='method',values='balanced'))
with drift:
    st.write('Source balanced accuracy after full fine-tuning, with a fixed threshold and with a validation-adjusted threshold.')
    if Path('results/metrics.csv').exists():
        st.dataframe(m[m.method=='full'].pivot_table(index=['net','patients'],columns='domain',values='balanced'))
    else:st.info('Import expanded metrics to compare thresholds. Pilot AUROC and balanced accuracy appear below.')
    st.dataframe(df[df.domain=='source'])
