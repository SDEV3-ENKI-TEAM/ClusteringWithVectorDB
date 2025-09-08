import json, os, time, argparse
from sentence_transformers import SentenceTransformer
from cluster import perform_clustering
from dotenv import load_dotenv
from collections import defaultdict

load_dotenv()

# 1. 벡터 DB setup
from langchain_chroma import Chroma
from db_setup import vectorstore

embedding_model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')

vectorstore = Chroma(
    collection_name="my_log_db",
    embedding_function=embedding_model,
    client=vectorstore,
)

collection = vectorstore._collection

retriever = vectorstore.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"score_threshold": 0.7},  
)


# (전처리+자연어 요약된)로그 불러오기
def load_summaries(filepath):
    try:
        with open(filepath, 'r', encoding='utf-8-sig') as f:
            data = json.load(f)
        print("Success load items\n")
        return [item for item in data if 'summary' in item and item['summary']]
    except Exception as e:
        print(f"🚨 오류: {filepath} 파일 로드 중 문제 발생 - {e}")
        return None

def save_clusters_to_txt(summaries, labels, items, filename="clustering_report.txt"):
    clusters = defaultdict(list)
    for item, summary, label in zip(items, summaries, labels):
        clusters[label].append((summary, item.get('source_file', 'N/A')))

    sorted_clusters = sorted(clusters.items())

    with open(filename, 'w', encoding='utf-8') as f:
        f.write("--- 📊 클러스터링 결과 보고서 ---\n\n")

        num_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        num_noise = list(labels).count(-1)

        f.write(f"총 {num_clusters}개의 클러스터와 {num_noise}개의 노이즈 포인트를 찾았습니다.\n\n")

        for label, grouped_items in sorted_clusters:
            if label == -1:
                f.write(f"### 🗑️ 노이즈 (Noise) 포인트 ({len(grouped_items)}개) ###\n")
            else:
                f.write(f"### 📦 클러스터 {label} ({len(grouped_items)}개) ###\n")

            for summary, source in grouped_items:
                f.write(f"  - (출처: {source}) {summary.splitlines()[0]}...\n")
            f.write("-" * 20 + "\n")
    print(f"✅ 클러스터링 결과가 '{filename}' 파일에 저장되었습니다.")

# 클러스터 ID를 메타데이터로 벡터 DB에 저장
# 여기서 클러스터 ID는 어떤 그룹에 속하는지를 나타내는 레이블 번호
def build_database(data_filepath):

    items = load_summaries(data_filepath)
    if not items: 
        print("Could not find data from file\n")
        return
    
    summaries = [item['summary'] for item in items]
    embeddings = embedding_model.encode(summaries, show_progress_bar=True)

    # dbscan 클러스터링
    cluster_labels = perform_clustering(embeddings)
    if cluster_labels is None: return

    save_clusters_to_txt(summaries, cluster_labels, items)

    metadatas = []
    for item, label in zip(items, cluster_labels):
        
        meta = {
            'source_file': item['source_file'], 
            'cluster_id': int(label),
            'behavior_type': 'malicious' # 실제 라벨로 변경 필요
        }
        metadatas.append(meta)

    ids = [f"id_{i}" for i in range(len(summaries))]
    
    collection.add(
        embeddings=embeddings.tolist(),
        documents=summaries,
        metadatas=metadatas,
        ids=ids
    )

# 새로운 로그 입력해 검색하는 함수
def add_and_classify_log(new_log_summary, source, top_k):

    new_embedding = embedding_model.encode(new_log_summary).tolist()

    results = collection.query(query_embeddings=[new_embedding], n_results=1)
    
    predicted_cluster_id = -1 
    if results['ids'][0]:
        predicted_cluster_id = results['metadatas'][0][0]['cluster_id']
        print(f"\n이 로그는 기존 '클러스터 {predicted_cluster_id}'와 가장 유사하게 분류되었습니다.")
    else:
        print("DB에 유사한 항목이 없어 '노이즈(-1)'로 분류합니다.")

    print(f"\n📂 '클러스터 {predicted_cluster_id}' 내에서 가장 유사한 상위 {top_k}개 사례 검색 중...")
    
    filtered_results = collection.query(
        query_embeddings=[new_embedding],
        n_results=top_k,
        where={"cluster_id": predicted_cluster_id}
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

def main():
    parser = argparse.ArgumentParser(description="위협 인텔리전스 벡터 DB를 빌드, 쿼리, 확장하는 시스템입니다.")
    subparsers = parser.add_subparsers(dest="command", required=True, help="실행할 명령: 'build' 또는 'query' 또는 'add'")

    parser_build = subparsers.add_parser('build', help="데이터셋으로 위협 인텔리전스 DB를 구축합니다.")
    parser_build.add_argument("--datapath", required=True, help="JSON 파일 경로")

    parser_add = subparsers.add_parser('add', help="새로운 로그를 DB에 추가하고, 분류한 뒤, 유사 사례를 검색합니다.")
    parser_add.add_argument("--log", required=True, help="분석하고 DB에 추가할 새로운 로그 요약 문장")
    parser_add.add_argument("--source", default="new_live_log", help="새로운 로그의 출처")
    parser_add.add_argument("--top_k", type=int, default=3, help="가장 유사한 결과 N개를 보여줍니다.")

    args = parser.parse_args()

    if args.command == "build":
        build_database(args.datapath)
    elif args.command == "add":
        add_and_classify_log(args.log, args.source, args.top_k)

if __name__ == "__main__":
    main()