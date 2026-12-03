from sentence_transformers import SentenceTransformer
m = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device="cpu")
e = m.encode(["Lương bao nhiêu?", 
              "What is the salary range?", 
              "Mức thu nhập hấp dẫn", 
              "Biết Docker là lợi thế"], 
              normalize_embeddings=True)
print((e @ e.T).round(2))