import streamlit as st
import pandas as pd
import numpy as np
import joblib
import requests
import os
from scipy.spatial import cKDTree

base_path = os.path.dirname(__file__)
model_path = os.path.join(base_path, 'HDB_PRICE_PREDICTOR_MODEL.joblib')
model = joblib.load(model_path)

# DISTANCE TO DHOBY GHAUT (FEATURE 7)
mrt = pd.read_csv('DATASETS/mrt_stations_updated.csv')
dhoby_x = mrt.loc[mrt['station_name'] == 'Dhoby Ghaut', 'X'].values[0]
dhoby_y = mrt.loc[mrt['station_name'] == 'Dhoby Ghaut', 'Y'].values[0]

# DISTANCE TO NEAREST STATION & NUMBER OF LINES IN 500M RADIUS (FEATURES 8 & 9)
mrt_tree = cKDTree(mrt[['X', 'Y']].values)
all_lines = mrt['line'].tolist()

# NUMBER OF BUS STOPS IN 400M RADIUS (FEATURE 10)
bus = pd.read_csv('DATASETS/bus_stops_updated.csv')
bus_tree = cKDTree(bus[['X', 'Y']].values)

# DISTANCE TO NEAREST TOP 15 PRIMARY SCHOOLS (FEATURE 11)
tps_data = pd.read_csv('DATASETS/top_primary_schools_updated.csv')
school_tree = cKDTree(tps_data[['X', 'Y']].values)

# DISTANCE TO NEAREST MALL (FEATURE 12)
mall_data = pd.read_csv('DATASETS/mall_list_updated.csv')
mall_tree = cKDTree(mall_data[['X', 'Y']].values)

# DISTANCE TO NEAREST HAWKER CENTRE (FEATURE 13)
hc_data = pd.read_csv('DATASETS/hawker_centre_updated.csv')
hc_tree = cKDTree(hc_data[['X', 'Y']].values)

# DISTANCE TO NEAREST SUPERMARKET (FEATURE 14)
shop_data = pd.read_csv('DATASETS/supermarket_list_updated.csv')
shop_tree = cKDTree(shop_data[['X', 'Y']].values)

# HDB RESALE PRICE INDEX QUARTERLY (FEATURE 15) 
hriq = pd.read_csv('DATASETS/hdbresalepriceindexquarterly.csv')

def get_api_key():

    url = "https://www.onemap.gov.sg/api/auth/post/getToken"
                
    payload = {
                "email": st.secrets["ONEMAP_EMAIL"],
                "password": st.secrets["ONEMAP_PASSWORD"]
                }
                
    response = requests.request("POST", url, json=payload)
    data = response.json()
   
    KEY = data["access_token"]

    return KEY
    
# 2. UI Configuration
st.set_page_config(page_title="HDB Price Predictor", page_icon="🏠",layout="wide")
st.title("HDB Resale Price Predictor 🇸🇬 ")
st.markdown("Enter the flat details below to estimate the market value.")
st.divider()

with st.sidebar:
    st.title("Technical Specs ⚙️")
    st.markdown("**Model:** LightGBM Regressor")
    st.subheader("Model Performance")
    st.metric("Model Accuracy (R²)", "0.982")
    st.metric("Mean Absolute Error", "$17,700")

address = st.text_input("Full Address", placeholder="e.g. 230 Compassvale Walk 540230")

# 3. User Inputs (6 Features)
st.subheader("User Inputs")
col1, col2 = st.columns(2)

with col1:
    town = st.selectbox("Town", [
        'SENGKANG','PUNGGOL','WOODLANDS','TAMPINES','YISHUN',
        'JURONG WEST','BEDOK','HOUGANG','CHOA CHU KANG','BUKIT BATOK',
        'ANG MO KIO','BUKIT MERAH','BUKIT PANJANG','TOA PAYOH','SEMBAWANG',
        'KALLANG/WHAMPOA','PASIR RIS','QUEENSTOWN','GEYLANG','CLEMENTI',
        'JURONG EAST','SERANGOON','BISHAN','CENTRAL AREA','MAIRINE PARADE',
        'BUKIT TIMAH'
    ])
    flat_type = st.selectbox("Flat Type", ['1 ROOM', '2 ROOM', '3 ROOM', '4 ROOM', '5 ROOM', 'EXECUTIVE', 'MULTI-GENERATION'])
    flat_model = st.selectbox("Flat Model", ['Improved', 'New Generation', 'Model A', 'Standard',
                                              'Apartment', 'Maisonette', 'Simplified','Premium Apartment', 'DBSS', 
                                              'Model A2', '2-room', 'Model A-Maisonette', 'Adjoined flat', 'Type S1', 
                                              'Type S2', 'Premium Apartment Loft', 'Terrace', 'Multi Generation', '3Gen', 
                                              'Improved-Maisonette', 'Premium Maisonette'])

with col2:
    storey_range_avg = st.slider("Average Storey (e.g. 5 for 04-06)", 1, 50, 5)
    floor_area_sqm = st.number_input("Floor Area (sqm)", min_value=30.0, max_value=300.0, value=90.0)
    remaining_lease_months = st.number_input("Remaining Lease (Total Months)", min_value=1, max_value=1200, value=900)
    
def get_coordinates(address, KEY):
    url = f"https://www.onemap.gov.sg/api/common/elastic/search?searchVal={address}&returnGeom=Y&getAddrDetails=Y&pageNum=1"
    headers = {"Authorization": KEY}
    
    response = requests.get(url, headers=headers)
    data = response.json() 
    
    if data['found'] > 0:
        top_result = data['results'][0]
        x_coord = top_result['X']
        y_coord = top_result['Y']
        lat = top_result['LATITUDE']
        lon = top_result['LONGITUDE']
        
        return x_coord, y_coord, lat, lon
    else:
        return None, None, None, None
    
def get_remaining_features(x_coord,y_coord):

    x_coord = float(x_coord)
    y_coord = float(y_coord)
    point = [x_coord,y_coord]

    # DISTANCE TO DHOBY GHAUT (FEATURE 7)
    dist_to_dhoby = np.sqrt((x_coord  - dhoby_x)**2 + (y_coord  - dhoby_y)**2)

    # DISTANCE TO DHOBY GHAUT & NUMBER OF LINES IN 500M RADIUS (FEATURE 8)
    dist_nearest_station, index_nearest = mrt_tree.query(point, k=1)
    
    # NUMBER OF LINES IN 500M RADIUS (FEATURE 9)
    indices_500m = mrt_tree.query_ball_point(point, r=500)
    unique_lines = {all_lines[i] for i in indices_500m}
    total_lines_500m = len(unique_lines)

    # NUMBER OF BUS STOPS IN 400M RADIUS (FEATURE 10)
    bus_indices = bus_tree.query_ball_point(point, r=400)
    bus_count_400m = len(bus_indices)

    # DISTANCE TO NEAREST TOP 15 PRIMARY SCHOOLS (FEATURE 11)
    dist_nearest_elite_school, _ = school_tree.query(point, k=1)

    # DISTANCE TO NEAREST MALL (FEATURE 12)
    dist_nearest_mall, _ = mall_tree.query(point, k=1)

    # DISTANCE TO NEAREST HAWKER CENTRE (FEATURE 13)
    dist_nearest_hawker_centre, _ = hc_tree.query(point, k=1)

    # DISTANCE TO NEAREST SUPERMARKET (FEATURE 14)
    dist_nearest_supermarket, _ = shop_tree.query(point, k=1)

    # HDB RESALE PRICE INDEX QUARTERLY (FEATURE 15) 
    latest_index_value = hriq['index'].iloc[-1]

    return (dist_to_dhoby, dist_nearest_station, total_lines_500m, 
            bus_count_400m, dist_nearest_elite_school, dist_nearest_mall, 
            dist_nearest_hawker_centre, dist_nearest_supermarket, latest_index_value)

if st.button("Calculate Valuation"):
    if not address:
        st.error("Please enter an address first!")
    else:
        with st.spinner("Fetching coordinates and calculating features..."):
            KEY = get_api_key()
            x, y, lat, lon = get_coordinates(address, KEY)
            
            if x:
                (d_dhoby, d_mrt, lines_500, bus_400, d_school, 
                 d_mall, d_hawker, d_shop, idx_val) = get_remaining_features(x, y)
                
                # match order
                input_df = pd.DataFrame([{
                    'town': town,
                    'flat_type': flat_type,
                    'flat_model': flat_model,
                    'storey_range_avg': storey_range_avg,
                    'floor_area_sqm': floor_area_sqm,
                    'remaining_lease_total_months': remaining_lease_months,
                    'dist_to_dhoby': d_dhoby,
                    'dist_nearest_station': d_mrt,
                    'total_lines_500m': lines_500,
                    'bus_count_400m': bus_400,
                    'dist_nearest_elite_school': d_school,
                    'index': idx_val, 
                    'dist_nearest_mall': d_mall,
                    'dist_nearest_hawker_centre': d_hawker,
                    'dist_nearest_supermarket': d_shop
                }])

                for col in ['town', 'flat_type', 'flat_model']:
                    input_df[col] = input_df[col].astype('category')

                # Predict & Revert Log Transformation
                y_pred_log = model.predict(input_df)
                final_price = np.expm1(y_pred_log)[0]

                st.divider()
                st.success(f"### Estimated Resale Value: ${final_price:,.2f}")
                st.balloons()
            else:
                st.error("Could not find that address. Please try again")

st.divider()
st.header("Interactive Market Insights 📈📉")
tableau_url = "<div class='tableauPlaceholder' id='viz1776711305798' style='position: relative'><noscript><a href='#'><img alt=' ' src='https:&#47;&#47;public.tableau.com&#47;static&#47;images&#47;HD&#47;HDB_RESALE_PRICE_VISUALISATION&#47;Sheet1&#47;1_rss.png' style='border: none' /></a></noscript><object class='tableauViz'  style='display:none;'><param name='host_url' value='https%3A%2F%2Fpublic.tableau.com%2F' /> <param name='embed_code_version' value='3' /> <param name='site_root' value='' /><param name='name' value='HDB_RESALE_PRICE_VISUALISATION&#47;Sheet1' /><param name='tabs' value='yes' /><param name='toolbar' value='no' /><param name='static_image' value='https:&#47;&#47;public.tableau.com&#47;static&#47;images&#47;HD&#47;HDB_RESALE_PRICE_VISUALISATION&#47;Sheet1&#47;1.png' /> <param name='animate_transition' value='yes' /><param name='display_static_image' value='yes' /><param name='display_spinner' value='yes' /><param name='display_overlay' value='yes' /><param name='display_count' value='no' /><param name='language' value='en-US' /></object></div>                <script type='text/javascript'>                    var divElement = document.getElementById('viz1776711305798');                    var vizElement = divElement.getElementsByTagName('object')[0];                    vizElement.style.width='100%';vizElement.style.height=(divElement.offsetWidth*0.75)+'px';                    var scriptElement = document.createElement('script');                    scriptElement.src = 'https://public.tableau.com/javascripts/api/viz_v1.js';                    vizElement.parentNode.insertBefore(scriptElement, vizElement);                </script>"
st.components.v1.html(tableau_url,height=1000, width=1600, scrolling=True)