"""UI layer shared by the latest answer and the experiment archive."""
import io,zipfile,json
from pathlib import Path
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from report import pdf

colors=['#0d9987','#ed8759','#5783d4','#9971c0','#d7a534','#578499','#8baf60','#d56382']
def chart(c,idx):
    labels=c['labels'];values=c['values']
    unit={'%':'%','percentage points':' pp'}.get(c['unit'],'')
    tip='%{y}: %{x:,.3~f}'+unit+'<extra></extra>'
    if c['kind']=='pie':
        fig=go.Figure(go.Pie(labels=labels,values=values,hole=.59,sort=False,
            textinfo='percent',textposition='inside',marker_colors=colors,
            hovertemplate='%{label} · %{value:,} (%{percent})<extra></extra>'))
        fig.update_layout(legend=dict(orientation='h',y=-.06,x=.5,xanchor='center'))
    elif c['kind']=='line':
        fig=go.Figure(go.Scatter(x=labels,y=values,mode='lines+markers',line=dict(color=colors[0],width=3)))
    else:
        fig=go.Figure(go.Bar(x=values,y=labels,orientation='h',marker_color=colors[0],
            text=[f'{v:,.3f}'.rstrip('0').rstrip('.')+unit for v in values],textposition='auto',hovertemplate=tip))
        fig.update_yaxes(type='category',autorange='reversed',automargin=True)
        fig.update_xaxes(ticksuffix=unit,showgrid=True)
    fig.update_layout(height=max(284,32*len(labels)+64),margin=dict(l=8,r=18,t=12,b=10),
                      paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',font_size=13)
    st.write(c['title'])
    st.plotly_chart(fig,key=idx,use_container_width=True,config={'displaylogo':False,'responsive':True})

def package(a,report):
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED) as z:
        for f in a.iterdir():
            if f.is_file() and f.name!='report.pdf' and f.suffix in ('.csv','.json','.py','.txt'):
                z.write(f,f.name)
        z.writestr('report.pdf',report)
    return b.getvalue()

def display(a,chat=False):
    r=json.loads((a/'results.json').read_text())
    if not chat:
        st.divider()
        st.subheader('Your answer')
        st.caption(r['prompt'])
    st.caption(' · '.join([r.get('plan',{}).get('provider','Saved run'),r['task'] if r['task']!='EDA' else 'Observed data',r.get('target') or 'No prediction target']))
    facts=r.get('facts',[])
    for first in range(0,len(facts),4):
        items=facts[first:first+4]
        for col,(label,value) in zip(st.columns(len(items)),items):
            col.metric(label,value)
    findings=r.get('findings',[])
    for line in findings[:2]: st.write(line)
    if r.get('notes'): st.caption('  •  '.join(r['notes'][:3]))
    if r.get('ai_review'):
        st.caption(r['ai_review']['provider']+' interpretation · based on computed evidence')
        st.write(r['ai_review']['interpretation'])
    report=(a/'report.pdf').read_bytes() if (a/'report.pdf').exists() else pdf(r)
    pred=a/'predictions.csv'
    buttons=st.columns(3 if pred.exists() else 2)
    buttons[0].download_button('Download PDF',report,'report.pdf','application/pdf',use_container_width=True,key='pdf_'+a.name)
    buttons[1].download_button('Download ZIP',package(a,report),'analysis.zip','application/zip',use_container_width=True,key='zip_'+a.name)
    if pred.exists(): buttons[2].download_button('Predictions CSV',pred.read_bytes(),'predictions.csv','text/csv',use_container_width=True,key='pred_'+a.name)
    for i in range(0,len(r.get('charts',[])),2):
        row=r['charts'][i:i+2]
        for j,(col,c) in enumerate(zip(st.columns(len(row)),row)):
            with col.container(border=True): chart(c,a.name+str(i+j))
    for line in findings[2:]: st.write(line)
    if r.get('breakdown') or r.get('associations'):
        with st.expander('Group comparisons and statistical tests'):
            if r.get('breakdown'): st.dataframe(pd.DataFrame(r['breakdown']),hide_index=True)
            if r.get('associations'):
                st.caption('High and low values are group means, or proportions from 0 to 1. Adjusted p-values test the field across all eligible groups.')
                st.dataframe(pd.DataFrame(r['associations']),hide_index=True)
    if r.get('ai_review') and r['ai_review'].get('checks'):
        with st.expander('AI interpretation caveats'):
            for note in r['ai_review']['checks']: st.write(note)
    if r.get('cross_validation'):
        st.caption('Three-fold '+r['cross_validation']['model']+' CV: '+str(round(r['cross_validation']['mean'],4))+' '+r['cross_validation']['metric'])
    for file in ('forecast.csv','anomalies.csv'):
        if (a/file).exists():
            st.dataframe(pd.read_csv(a/file).head(100))
            st.download_button('Download '+file,(a/file).read_bytes(),file,key=file+a.name)
    if r.get('recommendations'):
        st.subheader('What to investigate next')
        for tip in r['recommendations']: st.write('• '+tip)
    if r['scores']:
        st.subheader('Model performance')
        best,measure,n=st.columns(3)
        best.metric('Selected on validation',r['winner'])
        metric=r['metric']
        measure.metric('Test '+metric.replace('Negative ',''),f"{r['test']:.2%}" if metric=='Accuracy' else f"{abs(r['test']):,.4g}")
        n.metric('Test rows',r.get('test_rows','–'))
        with st.expander('Compare models and feature importance'):
            st.caption('Validation scores · higher is better')
            st.bar_chart(pd.Series(r['scores']),color='#0d9987')
            st.caption('Permutation importance · score decrease after shuffling a feature')
            st.bar_chart(pd.Series(r['importance']).nlargest(15),color='#5783d4')
            if r.get('class_metrics'):
                st.write('Held-out classification metrics')
                st.dataframe(pd.DataFrame({k:v for k,v in r['class_metrics'].items() if isinstance(v,dict)}).T)
            if (a/'confusion.csv').exists():
                st.caption('Confusion matrix · actual classes on rows, predicted classes on columns')
                st.dataframe(pd.read_csv(a/'confusion.csv',index_col=0))
        if pred.exists():
            with st.expander('Prediction preview'):
                data=pd.read_csv(pred)
                fields=['prediction','split']+([r['target']] if r['target'] else [])
                st.caption('New rows have no known outcome. Training predictions are in-sample. The final metric uses only held-out data.')
                st.dataframe(data.sort_values('split',key=lambda s:s.map({'new':0,'held-out test':1,'validation':2,'training':3})).loc[:,fields+[k for k in data if k not in fields]].head(200))
    with st.expander('Data quality and assumptions'):
        st.write(f"{r['rows']:,} source rows · {r['duplicates']:,} duplicates · {r['missing']:,} missing cells")
        st.dataframe(pd.read_csv(a/'profile.csv'))
        for note in r.get('notes',[])+r.get('drift',[]): st.write('• '+note)

    for col,fn in zip(st.columns(3),['clean.csv','model.json','statistics.csv']):
        if (a/fn).exists(): col.download_button(fn,(a/fn).read_bytes(),fn,use_container_width=True,key=fn+a.name)
