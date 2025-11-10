from sentence_transformers import SentenceTransformer

model = SentenceTransformer("google/embeddinggemma-300m")

sentences = [
    "Gia Lai khẩn trương khắc phục thiệt hại trường, lớp sau bão Kalmaegi",
    "Gia Lai trong bão Kalmaegi: Bài học ứng phó thiên tai bằng bản lĩnh, tình người"
]

# hoặc encode_document
embeddings = model.encode(sentences)

print(embeddings.shape)  


similarities = model.similarity(embeddings[0:1], embeddings[1:2])
print(similarities)  