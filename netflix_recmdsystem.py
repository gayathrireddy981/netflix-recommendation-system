#!/usr/bin/env python
# coding: utf-8

# # Import libraries

# In[1]:


import pandas as pd
import numpy as np

import matplotlib.pyplot as plt

import networkx as nx

import math as math

import time 


# # Datatset

# In[3]:


data = pd.read_csv("C:/Users/Gayathri reddy/OneDrive/Desktop/netflix_titles 2.csv")
data


# # Analysing the data
# 

# In[4]:


data.info()


# In[5]:


data.info()


# In[5]:


data.describe()


# In[6]:


data.isna().sum()


# # Pre-processing the dataset

# In[7]:


data["date_added"] = pd.to_datetime(data['date_added'])
data['Day'] = data['date_added'].dt.day
data['Month'] = data['date_added'].dt.month
data['Year'] = data['date_added'].dt.year


# In[8]:


# adding empty list for NAN data else adding the values in the list

data['directors'] = data['director'].apply(lambda l: [] if pd.isna(l) else [i.strip() for i in l.split(",")])
data['categories'] = data['listed_in'].apply(lambda l: [] if pd.isna(l) else [i.strip() for i in l.split(",")])
data['actors'] = data['cast'].apply(lambda l: [] if pd.isna(l) else [i.strip() for i in l.split(",")])
data['countries'] = data['country'].apply(lambda l: [] if pd.isna(l) else [i.strip() for i in l.split(",")])


# In[18]:


data = data.drop(columns=['director','listed_in','cast','country'])
data.head()


# # Converting data to draw graph
# ### K-Means Clustering
# & TF-IDF

# In[9]:


from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sklearn.cluster import MiniBatchKMeans

# tfidf matrix with description
start_time = time.time()
Description = data['description']
vector = TfidfVectorizer(max_df=0.4, min_df=1, stop_words='english', lowercase=True, use_idf=True, norm=u'l2', smooth_idf=True )
tfidf = vector.fit_transform(Description)


# In[10]:


k = 10
n_init = 3  # Set the value of n_init explicitly
kclusters = MiniBatchKMeans(n_clusters=k, n_init=n_init)
kclusters.fit(tfidf)
centers = kclusters.cluster_centers_.argsort()[:,::-1] 
terms = vector.get_feature_names_out()


# In[11]:


transforming_data = vector.transform(data['description'])
data['cluster'] = kclusters.predict(transforming_data) 
data['cluster'].value_counts().head()         
print(data['cluster'].value_counts())


# In[12]:


def searching_similar_movies(tfidf_matrix, index, top_n = 5):
    cosine_similarities = linear_kernel(tfidf_matrix[index:index+1], tfidf_matrix).flatten()
    #related_docs_indices = [i for i in cosine_similarities.argsort()[::-1] if i != index]
    related_docs_indices = []
    for i in cosine_similarities.argsort()[::-1]:
        if i != index:
            related_docs_indices.append(i)


    return [index for index in related_docs_indices][0:top_n]  


# # Building Networkx Graph model

# In[13]:


Gp = nx.Graph(label="MOVIE")
start_time = time.time()
for i, rowi in data.iterrows():
    if (i%1000==0):
        print(" iter {} -- {} seconds --".format(i,time.time() - start_time))
    Gp.add_node(rowi['title'],key=rowi['show_id'],label="MOVIE",mtype=rowi['type'],rating=rowi['rating'])
    for item in rowi['actors']:
        Gp.add_node(item,label="PERSON")
        Gp.add_edge(rowi['title'], item, label="ACTED_IN")
    for item in rowi['categories']:
        Gp.add_node(item,label="CAT")
        Gp.add_edge(rowi['title'], item, label="CAT_IN")
    for item in rowi['directors']:
        Gp.add_node(item,label="PERSON")
        Gp.add_edge(rowi['title'], item, label="DIRECTED")
    for item in rowi['countries']:
        Gp.add_node(item,label="COU")
        Gp.add_edge(rowi['title'], item, label="COU_IN")
    
    indices = searching_similar_movies(tfidf, i, top_n = 5)
    snode="Sim("+rowi['title'][:15].strip()+")"        
    Gp.add_node(snode,label="SIMILAR")
    Gp.add_edge(rowi['title'], snode, label="SIMILARITY")
    for item in indices:
        Gp.add_edge(snode, data['title'].loc[item], label="SIMILARITY")
print(" finish -- {} seconds --".format(time.time() - start_time))        


# # Building Recommendation model

# In[14]:


def recommendations(root):
    common_dict = {}
    for e in Gp.neighbors(root):
        for e2 in Gp.neighbors(e):
            if e2==root:
                continue
            if Gp.nodes[e2]['label']=="MOVIE":
                common = common_dict.get(e2)
                if common==None:
                    common_dict.update({e2 : [e]})
                else:
                    common.append(e)
                    common_dict.update({e2 : common})
    movies=[]
    weight=[]
    for key, values in common_dict.items():
        w=0.0
        for e in values:
            w=w+1/math.log(Gp.degree(e))
        movies.append(key) 
        weight.append(w)
    
    result = pd.Series(data=np.array(weight),index=movies)
    result.sort_values(inplace=True,ascending=False)        
    return result


# # Testing the model

# In[20]:


result1 = recommendations("Ocean's Twelve")
result2 = recommendations("Ocean's Thirteen")     
result3 = recommendations("The Devil Inside")
result4 = recommendations("Stranger Things")
print("-"*40+"\n Recommendation for 'Ocean's Twelve'\n"+"--"*40)
print(result1.head())
print("-"*40+"\n Recommendation for 'Ocean's Thirteen'\n"+"--"*40)
print(result2.head())
print("-"*40+"\n Recommendation for 'Belmonte'\n"+"-"*40)
print(result3.head())
print("-"*40+"\n Recommendation for 'Stranger Things'\n"+"--"*40)
print(result4.head())


# In[ ]:





# In[ ]:




