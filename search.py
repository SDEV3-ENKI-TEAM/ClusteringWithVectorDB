from db_setup import embedding_model, collection, retriever


# 새로운 로그 입력해 검색하는 함수
def search_log(new_log_summary, top_k):

    new_embedding = embedding_model.encode(new_log_summary).tolist()

    results = collection.query(query_embeddings=[new_embedding], n_results=1)
    
    predicted_cluster_id = -1 
    if results['ids'][0]:
        predicted_cluster_id = results['metadatas'][0][0]['cluster_id']
        print(f"\n이 로그는 기존 '클러스터 {predicted_cluster_id}'와 가장 유사하게 분류되었습니다.")
    else:
        print("DB에 유사한 항목이 없어 '노이즈(-1)'로 분류합니다.")

    print(f"\n '클러스터 {predicted_cluster_id}' 내에서 가장 유사한 상위 {top_k}개 사례 검색 중...")
    
    filtered_results = collection.query(
        query_embeddings=[new_embedding],
        n_results=top_k,
        # where={"cluster_id": predicted_cluster_id}
    )

    if not filtered_results['documents'][0]:
         print("   해당 클러스터 내에 다른 유사 사례가 없습니다.")
    else:
        for i, doc in enumerate(filtered_results['documents'][0]):
            similarity = 1 - filtered_results['distances'][0][i]
            metadata = filtered_results['metadatas'][0][i]
            print(f"\n{i+1}. 유사도: {similarity:.4f} (출처: {metadata.get('source_file', 'N/A')})")
            print(f"   요약: {doc.splitlines()[0]}...")
    print("="*50)
