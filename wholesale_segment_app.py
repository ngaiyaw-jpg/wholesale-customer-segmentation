import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN

st.image("logo.png", width='stretch')

st.set_page_config(page_title = "Wholesale Client Segmentation Dashboard", page_icon = "🛒", layout = "wide")

# data and saved files
df = pd.read_csv('Wholesale_customers_data.csv')
spend_cols = ['Fresh', 'Milk', 'Grocery', 'Frozen', 'Detergents_Paper', 'Delicassen']

segment_model = pickle.load(open('wholesale_kmeans.pkl', 'rb'))
spend_scaler = pickle.load(open('wholesale_scaler.pkl', 'rb'))
pca = pickle.load(open('wholesale_pca.pkl', 'rb'))
upper_limits = pickle.load(open('wholesale_limits.pkl', 'rb'))
k_scores = pd.read_csv('wholesale_k_scores.csv').round(3)

# same steps as in the notebook: cut, scale, predict
all_prepared = pd.DataFrame(np.minimum(df[spend_cols].values, upper_limits), columns = spend_cols)
all_scaled = pd.DataFrame(spend_scaler.transform(all_prepared), columns = spend_cols)
df['Segment'] = segment_model.predict(all_scaled)

# extra method from the notebook: DBSCAN (eps = 1.2, min_samples = 7), -1 = unusual client
df['DBSCAN'] = DBSCAN(eps = 1.2, min_samples = 7).fit_predict(all_scaled)

map_points = pca.transform(all_scaled)
df['PCA1'] = map_points[:, 0]
df['PCA2'] = map_points[:, 1]

df['Channel name'] = df['Channel'].map({1: 'Horeca (hotel / restaurant / cafe)', 2: 'Retail'})
df['Region name'] = df['Region'].map({1: 'Lisbon', 2: 'Oporto', 3: 'Other region'})

segment_avg = df.groupby('Segment')[spend_cols].mean()
all_avg = df[spend_cols].mean()
segment_size = df['Segment'].value_counts().sort_index()

# names and offers, from the notebook results
segment_names = ["Small all-round buyers", "Grocery and cleaning heavy buyers", "Fresh and frozen heavy buyers"]
segment_story = [
    "Spends less than the other groups in every product group. Mostly hotels, restaurants and cafes.",
    "Spends a lot on Grocery, Milk and Detergents_Paper. Almost all of them are retail shops.",
    "Spends a lot on Fresh and Frozen food. Most of them are hotels, restaurants and cafes."]
segment_offer = [
    "Offer: bundles of the products they already buy, to make the order a little bigger.",
    "Offer: bulk discounts and a regular delivery plan for grocery and cleaning products.",
    "Offer: priority delivery of fresh products and packages of frozen food."]
segment_color = ['#1f77b4', '#d62728', '#2ca02c']

# sidebar
st.sidebar.image('PU.jpg')
st.sidebar.markdown("### Student")
st.sidebar.text("Name: Ngai Yaw")
st.sidebar.text("ID: PIUS20240087")
st.sidebar.markdown("---")
st.sidebar.markdown("### About the project")
st.sidebar.write("K-Means groups **440 wholesale clients** by their yearly spending on six product groups.")
st.sidebar.write("Steps: cut the extreme values, scale, PCA for the map, K-Means with **k = 3**. DBSCAN is used as an extra tool to find unusual clients.")
with st.sidebar.expander("Look at the data"):
    st.dataframe(df[['Channel', 'Region'] + spend_cols + ['Segment']].head(100))

# title
st.title("🛒 Wholesale Client Segmentation Dashboard")
st.write("A wholesale distributor can group its clients by what they buy. Enter the yearly spending of a client to find the segment and a suggested offer.")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Clients", len(df))
col2.metric("Segments", 3)
col3.metric("Product groups", 6)
col4.metric("Silhouette score", float(k_scores.loc[k_scores['k'] == 3, 'silhouette'].iloc[0]))

tab1, tab2, tab3, tab4, tab5 = st.tabs(["🔎 Find a client's segment", "🗺️ Segment map", "📊 Segment profiles", "📈 How k was chosen", "⚠️ Unusual clients (DBSCAN)"])

# tab 1: find the segment of a client
with tab1:
    st.subheader("Yearly spending of the client (monetary units)")

    start_from = st.selectbox("Start from", ["Typical client of the whole data", "Segment 0 average", "Segment 1 average", "Segment 2 average"])

    if start_from == "Typical client of the whole data":
        start_values = df[spend_cols].median()
    else:
        start_values = segment_avg.loc[int(start_from.split()[1])]

    a, b, c = st.columns(3)
    fresh = a.number_input("Fresh", 0, 200000, int(start_values['Fresh']), 500, key = "fresh" + start_from)
    frozen = a.number_input("Frozen", 0, 200000, int(start_values['Frozen']), 500, key = "frozen" + start_from)
    milk = b.number_input("Milk", 0, 200000, int(start_values['Milk']), 500, key = "milk" + start_from)
    detergents = b.number_input("Detergents_Paper", 0, 200000, int(start_values['Detergents_Paper']), 500, key = "det" + start_from)
    grocery = c.number_input("Grocery", 0, 200000, int(start_values['Grocery']), 500, key = "grocery" + start_from)
    delicassen = c.number_input("Delicassen", 0, 200000, int(start_values['Delicassen']), 500, key = "deli" + start_from)

    if st.button("Find the segment", type = "primary"):
        new_client = pd.DataFrame([[fresh, milk, grocery, frozen, detergents, delicassen]], columns = spend_cols)
        new_prepared = pd.DataFrame(np.minimum(new_client.values, upper_limits), columns = spend_cols)
        new_scaled = pd.DataFrame(spend_scaler.transform(new_prepared), columns = spend_cols)
        new_segment = int(segment_model.predict(new_scaled)[0])

        # saved so the map tab can show the client
        st.session_state['client_point'] = pca.transform(new_scaled)[0]

        st.success("This client belongs to **Segment " + str(new_segment) + ": " + segment_names[new_segment] + "**")
        st.write(segment_story[new_segment])
        st.info(segment_offer[new_segment])

        m1, m2, m3 = st.columns(3)
        m1.metric("Total yearly spending", format(int(new_client.values.sum()), ','))
        m2.metric("Biggest product group", new_client.iloc[0].idxmax())
        m3.metric("Clients in this segment", str(segment_size[new_segment]) + " (" + format(segment_size[new_segment] / len(df), '.0%') + ")")

        # the client and the average of the segment
        x = np.arange(len(spend_cols))
        fig1 = plt.figure(figsize = (8, 4))
        plt.bar(x - 0.2, new_client.iloc[0].values, width = 0.4, label = "This client", color = 'black')
        plt.bar(x + 0.2, segment_avg.loc[new_segment].values, width = 0.4, label = "Segment " + str(new_segment) + " average", color = segment_color[new_segment])
        plt.xticks(x, spend_cols, rotation = 20)
        plt.ylabel("Yearly spending")
        plt.title("The client compared with the average of the segment")
        plt.legend()
        st.pyplot(fig1)

        if (new_client.values > upper_limits).any():
            st.caption("Some values are bigger than the limits of the training data, so they were cut to the limit before the prediction (as in the notebook).")
    else:
        st.caption("Change the numbers and press the button.")

# tab 2: the map of all clients
with tab2:
    st.subheader("All clients on the PCA map")
    st.write("Six spending columns are reduced to two components (PCA) to draw the clusters. Each point is a client; the colour is the segment.")



    f1, f2 = st.columns(2)
    pick_channel = f1.radio("Channel", ["All"] + sorted(df['Channel name'].unique()), horizontal = True)
    pick_region = f2.radio("Region", ["All"] + sorted(df['Region name'].unique()), horizontal = True)

    shown = df.copy()
    if pick_channel != "All":
        shown = shown[shown['Channel name'] == pick_channel]
    if pick_region != "All":
        shown = shown[shown['Region name'] == pick_region]


    fig2 = plt.figure(figsize = (8, 5))
    for seg in [0, 1, 2]:
        seg_points = shown[shown['Segment'] == seg]
        plt.scatter(seg_points['PCA1'], seg_points['PCA2'], s = 25, alpha = 0.7, color = segment_color[seg], label = "Segment " + str(seg) + ": " + segment_names[seg])

    if 'client_point' in st.session_state:
        plt.scatter(st.session_state['client_point'][0], st.session_state['client_point'][1], marker = '*', s = 400, color = 'gold', edgecolor = 'black', label = "Your client")

    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.legend(fontsize = 5)
    st.pyplot(fig2)
    st.caption(str(len(shown)) + " clients are shown. The two components keep " + format(pca.explained_variance_ratio_.sum(), '.1%') + " of the information.")

# tab 3: segment profiles
with tab3:
    st.subheader("What does each segment buy?")
    pick_segment = st.radio("Segment", ["Segment 0: " + segment_names[0], "Segment 1: " + segment_names[1], "Segment 2: " + segment_names[2]], horizontal = True)
    pick_segment = int(pick_segment[8])

    seg_data = df[df['Segment'] == pick_segment]
    retail_share = (seg_data['Channel'] == 2).mean()

    p1, p2, p3 = st.columns(3)
    p1.metric("Clients", len(seg_data))
    p2.metric("Retail shops", format(retail_share, '.0%'))
    p3.metric("Hotels, restaurants, cafes", format(1 - retail_share, '.0%'))

    st.write(segment_story[pick_segment])

    x = np.arange(len(spend_cols))
    fig3 = plt.figure(figsize = (8, 4))
    plt.bar(x - 0.2, all_avg.values, width = 0.4, label = "All clients", color = 'lightgray')
    plt.bar(x + 0.2, segment_avg.loc[pick_segment].values, width = 0.4, label = "Segment " + str(pick_segment), color = segment_color[pick_segment])
    plt.xticks(x, spend_cols, rotation = 20)
    plt.ylabel("Average yearly spending")
    plt.legend()
    st.pyplot(fig3)

    st.markdown("**Average spending of all segments**")
    st.dataframe(segment_avg.round(0).astype(int))

    st.markdown("**Channel of the clients in each segment**")
    channel_check = pd.crosstab(df['Segment'], df['Channel'].map({1: 'Horeca', 2: 'Retail'}))
    fig5 = plt.figure(figsize = (8, 4))
    ax5 = fig5.add_subplot(111)
    channel_check.plot(kind = 'bar', ax = ax5, color = ['#ff7f0e', '#9467bd'])
    ax5.set_xlabel("Segment")
    ax5.set_ylabel("Clients")
    ax5.set_title("Channel of the clients in each segment")
    plt.xticks(rotation = 0)
    st.pyplot(fig5)
    st.dataframe(channel_check)

# tab 4: how k was chosen
with tab4:
    st.subheader("How the number of clusters was chosen")

    fig4 = plt.figure(figsize = (11, 4))

    plt.subplot(1, 2, 1)
    plt.plot(k_scores['k'], k_scores['WCSS'], marker = 'o')
    plt.axvline(3, color = 'red', linestyle = '--')
    plt.title("Elbow method (WCSS)")
    plt.xlabel("k")
    plt.ylabel("WCSS")

    plt.subplot(1, 2, 2)
    plt.plot(k_scores['k'], k_scores['silhouette'], marker = 'o', color = 'green')
    plt.axvline(3, color = 'red', linestyle = '--')
    plt.title("Silhouette score")
    plt.xlabel("k")
    plt.ylabel("Silhouette score")
    st.pyplot(fig4)

    st.write("**Why k = 3?** The silhouette score is a little higher for k = 2 (0.396 against 0.366), but k = 2 only separates the big spenders on grocery. With k = 3 the fresh and frozen buyers (mostly restaurants and cafes) are a separate group, which is useful for the distributor. After k = 3 the silhouette score goes down and the elbow curve becomes flatter.")
    st.dataframe(k_scores)

# tab 5: DBSCAN, unusual clients
with tab5:
    st.subheader("Unusual clients found with DBSCAN (extra method)")
    st.write("DBSCAN looks for dense areas of clients. A client that is far from all the others is called noise (label -1). Settings: eps = 1.2, min_samples = 7, on the same scaled data.")

    noise_count = int((df['DBSCAN'] == -1).sum())
    d1, d2, d3 = st.columns(3)
    d1.metric("Normal clients (dense group)", len(df) - noise_count)
    d2.metric("Unusual clients (noise)", noise_count)
    d3.metric("Noise in Segment 1 or 2", int(((df['DBSCAN'] == -1) & (df['Segment'] != 0)).sum()))

    fig6 = plt.figure(figsize = (8, 5))
    normal = df[df['DBSCAN'] == 0]
    noise = df[df['DBSCAN'] == -1]
    plt.scatter(normal['PCA1'], normal['PCA2'], s = 25, alpha = 0.6, color = 'lightgray', label = "Dense group")
    plt.scatter(noise['PCA1'], noise['PCA2'], s = 35, color = 'red', label = "Noise (unusual)")
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.title("DBSCAN on the PCA map")
    plt.legend()
    st.pyplot(fig6)

    st.markdown("**K-Means segment against DBSCAN**")
    st.dataframe(pd.crosstab(df['Segment'], df['DBSCAN'].map({0: 'Dense group', -1: 'Noise'})))

    st.markdown("**Average spending: normal clients and noise clients**")
    st.dataframe(df.groupby(df['DBSCAN'].map({0: 'Dense group', -1: 'Noise'}))[spend_cols].mean().round(0).astype(int))

    st.write("The unusual clients spend much more than the others. Most of them are in Segment 1 or Segment 2, the segments of big spenders. DBSCAN is an extra tool to find big clients that need special attention, while K-Means gives the segments the distributor can use.")
