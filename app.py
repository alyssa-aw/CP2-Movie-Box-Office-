# 1. Import libraries and configure the application
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
import json
from pathlib import Path

st.set_page_config(page_title='BoxOffice AI', page_icon='🎬', layout='wide')
BASE = Path(__file__).resolve().parent

# Apply cinema-inspired styling to the interface
st.markdown("""<style>
[data-testid="stSidebar"] {background: linear-gradient(160deg,#260910,#09090B); border-right:1px solid #59451F;}
h1,h2,h3 {color:#D4AF37 !important;}
[data-testid="stMetric"] {background:#191316; border:1px solid #59451F; border-radius:12px; padding:16px;}
[data-testid="stMetricValue"] {color:#D4AF37;}
[data-testid="stMainBlockContainer"] {max-width:1450px;}
.cinema-hero {background:radial-gradient(ellipse at top,#700D20 0%,#191316 48%,#09090B 100%); border:1px solid #D4AF37; border-radius:16px; padding:48px 28px; margin-bottom:24px; text-align:center;}
.cinema-hero p {color:#FFF4E0; letter-spacing:3px;}
.cinema-hero h1 {font-family:Georgia,serif; font-size:clamp(32px,5vw,60px);}
</style>""", unsafe_allow_html=True)

# 2. Load the saved pipeline and exported results
@st.cache_resource
def load_model():
    return joblib.load(BASE / 'cp2_movie_box_office_model.joblib')

@st.cache_data
def read_csv(name):
    return pd.read_csv(BASE / name)

@st.cache_data
def load_metadata():
    return json.loads((BASE / 'run_metadata.json').read_text(encoding='utf-8'))

try:
    model = load_model()
    df = read_csv('modelling_ready.csv')
    best_model = load_metadata()['selected_model']
    encoder = model.named_steps['preprocessor'].named_transformers_['genre'].named_steps['encode']
    genre_options = sorted(g for g in encoder.get_feature_names_out().tolist() if g != 'unknown')
except Exception as exc:
    st.error(f'Unable to load project resources: {exc}')
    st.stop()

# 3. Validate inputs and generate a prediction
def predict_revenue(year, genres, rating, votes):
    if not all(np.isfinite([year, rating, votes])):
        raise ValueError('Inputs must be finite.')
    if not 2000 <= year <= 2024 or int(year) != year:
        raise ValueError('Select a year between 2000 and 2024.')
    if not genres or not set(genres).issubset(genre_options):
        raise ValueError('Select at least one valid genre.')
    if not 0 <= rating <= 10 or votes < 0 or int(votes) != votes:
        raise ValueError('Check rating and vote count.')
    data = pd.DataFrame([{'Year': year, 'Genres': ', '.join(genres),
                          'Rating': rating if votes > 0 else np.nan, 'Vote_Count': votes}])
    value = float(model.predict(data)[0])
    if not np.isfinite(value):
        raise ValueError('The model returned an invalid prediction.')
    return max(0.0, value)

# 4. Create navigation and reusable chart formatting
PAGES = ['Home', 'Box Office Prediction', 'Movie Analytics', 'Model Performance', 'About the System']
if 'navigation' not in st.session_state:
    st.session_state.navigation = 'Home'

def navigate(destination):
    st.session_state.navigation = destination

def chart(fig):
    fig.update_layout(template='plotly_dark', paper_bgcolor='#09090B', plot_bgcolor='#191316', colorway=['#B91C2C','#D4AF37','#700D20','#FFF4E0','#A67C52'], font_color='#FFF4E0')
    st.plotly_chart(fig, use_container_width=True)

with st.sidebar:
    st.title('🎬 BoxOffice AI')
    st.caption('Movie Box Office Success Prediction System')
    page = st.radio('Navigation', PAGES, key='navigation')
    st.divider()
    st.caption('Capstone Project 2 · Sunway University')
    st.caption('Information Systems (Data Analytics)')

# 5. Home page
if page == 'Home':
    # Display the cinema-inspired homepage banner
    st.markdown('<div class="cinema-hero"><p>★ &nbsp; WHERE CINEMA MEETS DATA &nbsp; ★</p><h1>BOXOFFICE AI</h1><p>Beyond the Screen. Into the Numbers.</p></div>', unsafe_allow_html=True)
    if (BASE / 'banner.jpg').exists():
        st.image(str(BASE / 'banner.jpg'), use_container_width=True)
    st.write('Explore historical movie box office performance and estimate worldwide revenue using machine learning.')
    cols = st.columns(4)
    for col, label, value in zip(cols, ['Movie records','Dataset period','Regression models','Predictor attributes'], [f'{len(df):,}','2000–2024','4','4']):
        col.metric(label,value)
    st.divider()
    for col, title, description, destination in zip(st.columns(3), ['Revenue Prediction','Movie Analytics','Model Performance'], ['Estimate worldwide revenue.','Explore historical movie trends.','Compare model evaluation results.'], PAGES[1:4]):
        with col:
            st.subheader(title)
            st.write(description)
            st.button('Open '+title, on_click=navigate, args=(destination,))
    st.header('How to use the system')
    st.write('Select the prediction page, enter movie attributes, generate an estimate and download your results.')
    st.button('Start Predicting', on_click=navigate, args=(PAGES[1],), type='primary')

# 6. Prediction page
elif page == 'Box Office Prediction':
    st.title('🎯 Box Office Prediction')
    st.write('Enter movie attributes to estimate worldwide revenue in USD.')
    with st.form('prediction_form'):
        title = st.text_input('Movie title (optional)', help='Used only to label the result, not as a predictor.')
        a,b = st.columns(2)
        year = a.selectbox('Release year', list(range(2024,1999,-1)))
        genres = b.multiselect('Movie genres', genre_options, format_func=str.title)
        rating = st.slider('Audience rating',0.0,10.0,7.0,0.1)
        votes = st.number_input('Audience vote count',min_value=0,value=1000,step=100)
        submitted = st.form_submit_button('Predict Worldwide Revenue',type='primary')
    if submitted:
        try:
            value = predict_revenue(year,genres,rating,votes)
            st.session_state['prediction_result'] = {'Movie Title':title or 'Untitled Movie','Year':year,'Genres':', '.join(genres),'Rating':rating if votes else None,'Vote Count':votes,'Estimated Worldwide Revenue (USD)':value,'Model':best_model}
        except Exception as exc:
            st.session_state.pop('prediction_result',None)
            st.error(f'Prediction unsuccessful: {exc}')
    if 'prediction_result' in st.session_state:
        result = st.session_state['prediction_result']
        st.subheader('Latest submitted prediction')
        st.metric('Estimated worldwide revenue (USD)',f"${result['Estimated Worldwide Revenue (USD)']:,.2f}")
        st.write('Selected model:',result['Model'])
        result_df = pd.DataFrame([result])
        st.dataframe(result_df,hide_index=True)
        st.download_button('Download prediction results',result_df.to_csv(index=False),'movie_prediction.csv','text/csv')
    st.warning('Historical metadata-based estimate, not a guaranteed pre-release forecast or profitability estimate. Ratings without votes are treated as missing.')

# 7. Historical movie analytics page
elif page == 'Movie Analytics':
    st.title('📊 Movie Analytics Dashboard')
    years = st.slider('Release year range',2000,2024,(2000,2024))
    d = df[df['Year'].between(*years)].copy()
    if d.empty:
        st.warning('No records match the selected years.')
        st.stop()
    a,b,c = st.columns(3)
    a.metric('Movie records',f'{len(d):,}')
    b.metric('Median revenue',f"${d['$Worldwide'].median():,.0f}")
    c.metric('Highest revenue',f"${d['$Worldwide'].max():,.0f}")
    a,b = st.columns(2)
    with a:
        chart(px.histogram(d,x='$Worldwide',nbins=40,title='Worldwide Revenue Distribution'))
    with b:
        annual = d.groupby('Year',as_index=False)['$Worldwide'].median()
        chart(px.line(annual,x='Year',y='$Worldwide',markers=True,title='Median Worldwide Revenue by Year'))
    # Separate multi-genre movies before counting genres
    g = d.assign(Genre=d['Genres'].fillna('Unknown').str.split(r'[,;|]')).explode('Genre')
    g['Genre'] = g['Genre'].str.strip().str.title()
    g = g[~g['Genre'].isin(['','Unknown'])]
    counts = g['Genre'].value_counts().head(15).rename_axis('Genre').reset_index(name='Movie Count')
    medians = g[g['Genre'].isin(counts['Genre'])].groupby('Genre',as_index=False)['$Worldwide'].median().sort_values('$Worldwide')
    a,b = st.columns(2)
    with a:
        chart(px.bar(counts.sort_values('Movie Count'),x='Movie Count',y='Genre',orientation='h',title='Most Frequent Movie Genres'))
    with b:
        chart(px.bar(medians,x='$Worldwide',y='Genre',orientation='h',title='Median Revenue by Popular Genre'))
    a,b = st.columns(2)
    with a:
        chart(px.scatter(d,x='Rating',y='$Worldwide',hover_name='Release Group',title='Audience Rating vs Worldwide Revenue'))
    with b:
        chart(px.scatter(d,x='Vote_Count',y='$Worldwide',hover_name='Release Group',title='Audience Vote Count vs Worldwide Revenue'))
    st.subheader('Historical Movie Records')
    search = st.text_input('Search movie title')
    if search:
        d = d[d['Release Group'].astype(str).str.contains(search,case=False,regex=False,na=False)]
    st.dataframe(d[['Release Group','Year','Genres','Rating','Vote_Count','$Worldwide']],hide_index=True)

# 8. Model performance page
elif page == 'Model Performance':
    st.title('🤖 Model Performance')
    st.success(f'Selected regression model: {best_model}')
    test = read_csv('final_test_metrics.csv')
    baseline = read_csv('baseline_test_metrics.csv')
    comparison = read_csv('optimized_comparison.csv')
    pred = read_csv('test_predictions.csv')
    imp = read_csv('feature_importance.csv')
    exp = read_csv('feature_experiments.csv')
    st.subheader('Independent Test Set Performance — Raw Predictions')
    a,b,c = st.columns(3)
    a.metric('MAE',f"${test['MAE'].iloc[0]:,.0f}")
    b.metric('RMSE',f"${test['RMSE'].iloc[0]:,.0f}")
    c.metric('R²',f"{test['R2'].iloc[0]:.4f}")
    st.dataframe(pd.concat([test,baseline],ignore_index=True),hide_index=True)
    with st.expander('User-facing non-negative prediction metrics'):
        st.dataframe(read_csv('display_policy_metrics.csv'),hide_index=True)
    st.subheader('Grouped Cross-Validation Comparison')
    metric = st.selectbox('Evaluation metric',['CV RMSE','CV MAE','CV R2'])
    chart(px.bar(comparison,x='Model',y=metric,color='Model',color_discrete_sequence=['#B91C2C','#D4AF37','#700D20','#FFF4E0','#A67C52'],title=f'Model Comparison: {metric}'))
    st.dataframe(comparison,hide_index=True)
    st.caption('Lower MAE and RMSE are better; higher R² is generally better. Model selection uses cross-validation, not the independent test set.')
    a,b = st.columns(2)
    with a:
        fig = px.scatter(pred,x='Actual',y='Predicted',hover_name='Movie',title='Actual vs Predicted Worldwide Revenue')
        low = min(0,pred['Actual'].min(),pred['Predicted'].min())
        high = max(pred['Actual'].max(),pred['Predicted'].max())
        fig.add_shape(type='line',x0=low,y0=low,x1=high,y1=high,line=dict(dash='dash',color='#D4AF37'))
        chart(fig)
    with b:
        chart(px.bar(imp,x='Importance',y='Feature',error_x='SD',orientation='h',title='Permutation Feature Importance'))
    chart(px.histogram(pred,x='Residual',nbins=35,title='Distribution of Prediction Residuals'))
    chart(px.bar(exp,x='Features',y='CV RMSE',title='Feature Contribution Experiment'))
    st.caption('Permutation importance indicates predictive contribution, not causality.')

# 9. About page
elif page == 'About the System':
    st.title('ℹ️ About BoxOffice AI')
    st.header('Research Aim')
    st.write('To develop a machine learning-based movie box office success prediction system using historical movie data to estimate worldwide box office revenue and support data-driven decision-making within the entertainment industry.')
    st.header('Research Objectives')
    st.markdown('1. Determine and evaluate factors influencing movie box office success.\n2. Create regression models to predict worldwide box office revenue.\n3. Compare and assess the performance of the regression models.')
    st.header('Dataset and Methodology')
    st.write(f'Enhanced Box Office Data (2000–2024), Kaggle. Processed records: {len(df):,}.')
    st.write('Predictors: release year, genres, audience rating and vote count. Four regression models and a median baseline were compared using grouped cross-validation. The selected regression model was evaluated on a held-out test set.')
    st.header('Limitations')
    st.markdown('- Historical data from 2000–2024.\n- Budget, marketing expenditure and actor popularity are not predictors.\n- Audience metadata is generally available after audience exposure.\n- Revenue is not profitability. Predictions are estimates, not guarantees.')
    st.header('Technologies')
    st.write('Google Colab, Python, Pandas, NumPy, Scikit-learn, XGBoost, Joblib, Plotly, GitHub and Streamlit.')

# 10. Display a common footer
st.divider()
st.caption('BoxOffice AI | Capstone Project 2 | Academic and research purposes')
