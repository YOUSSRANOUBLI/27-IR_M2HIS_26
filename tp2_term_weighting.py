from collections import Counter

def compute_tf(document):
    """
    Calcule la fréquence brute des termes dans un document.
    """
    return Counter(document.split())


# Test de la fonction
D1 = "information retrieval retrieval system"

print(compute_tf(D1))
import pandas as pd

# 1. Définir les documents
documents = {
    "D1": "information retrieval retrieval system",
    "D2": "information system system system",
    "D3": "retrieval model system",
    "D4": "information retrieval model model"
}

# 2. Définir le vocabulaire
vocabulary = ["information", "retrieval", "system", "model"]

# 3. Construire la matrice TF
tf_matrix = {}

for doc_name, document in documents.items():
    tf = compute_tf(document)

    tf_matrix[doc_name] = [tf[word] for word in vocabulary]

# 4. Afficher la matrice
df_tf = pd.DataFrame(
    tf_matrix,
    index=vocabulary
).T

print(df_tf)
def compute_normalized_tf(document):
    tf = compute_tf(document)
    total_words = len(document.split())

    normalized_tf = {}

    for word, frequency in tf.items():
        normalized_tf[word] = frequency / total_words

    return normalized_tf
#test
D1 = documents["D1"]

print(compute_normalized_tf(D1))

# Construire la matrice TF normalisée

normalized_tf_matrix = {}

for doc_name, document in documents.items():
    tf = compute_normalized_tf(document)

    normalized_tf_matrix[doc_name] = [
        tf.get(word, 0) for word in vocabulary
    ]

# Afficher la matrice
df_normalized_tf = pd.DataFrame(
    normalized_tf_matrix,
    index=vocabulary
).T

print(df_normalized_tf)


# Identifier les mots les plus fréquents

for doc_name, document in documents.items():

    tf = compute_tf(document)

    max_frequency = max(tf.values())

    most_frequent = [
        word for word, frequency in tf.items()
        if frequency == max_frequency
    ]

    print(doc_name, ":", most_frequent)
    
    
    #partie2
    
    # Calculer le Document Frequency

def compute_df(documents, vocabulary):

    df = {}

    for word in vocabulary:

        count = 0

        for document in documents.values():

            if word in document.split():
                count += 1

        df[word] = count

    return df


# Tester la fonction

df = compute_df(documents, vocabulary)

print("Document Frequency :", df)



import math

# Calcul de IDF-1
def compute_idf(df, n_documents):

    idf = {}

    for word, frequency in df.items():
        idf[word] = math.log10(n_documents / frequency)

    return idf


# Calcul de IDF-2
def compute_idf_smooth(df, n_documents):

    idf_smooth = {}

    for word, frequency in df.items():
        idf_smooth[word] = math.log10(1 + n_documents / frequency)

    return idf_smooth


# Tester les deux fonctions
n_documents = len(documents)

idf1 = compute_idf(df, n_documents)
idf2 = compute_idf_smooth(df, n_documents)

print("IDF-1 :", idf1)
print("IDF-2 :", idf2)


# Construire le tableau DF et IDF

df_idf_table = pd.DataFrame({
    "DF": df,
    "IDF-1": idf1,
    "IDF-2": idf2
})

print(df_idf_table)


#partie3


# Fonction pour calculer TF-IDF

def compute_tfidf(tf_values, idf_values):

    tfidf = {}

    for word, frequency in tf_values.items():
        tfidf[word] = frequency * idf_values[word]

    return tfidf


# Construire la matrice TF-IDF avec TF brut

tfidf_raw_matrix = {}

for doc_name, document in documents.items():

    tf = compute_tf(document)

    tfidf = compute_tfidf(tf, idf1)

    tfidf_raw_matrix[doc_name] = [
        tfidf.get(word, 0) for word in vocabulary
    ]

# Afficher la matrice
df_tfidf_raw = pd.DataFrame(
    tfidf_raw_matrix,
    index=vocabulary
).T

print("Matrice TF-IDF avec TF brut :")
print(df_tfidf_raw)


# Construire la matrice TF-IDF avec TF normalisé

tfidf_normalized_matrix = {}

for doc_name, document in documents.items():

    tf = compute_normalized_tf(document)

    tfidf = compute_tfidf(tf, idf1)

    tfidf_normalized_matrix[doc_name] = [
        tfidf.get(word, 0) for word in vocabulary
    ]

# Afficher la matrice
df_tfidf_normalized = pd.DataFrame(
    tfidf_normalized_matrix,
    index=vocabulary
).T

print("Matrice TF-IDF avec TF normalisé :")
print(df_tfidf_normalized)


#5

from sklearn.feature_extraction.text import TfidfVectorizer
